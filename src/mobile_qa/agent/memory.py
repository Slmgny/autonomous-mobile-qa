"""Exploration memory, state-graph tracking, and deterministic loop guardrails."""

from __future__ import annotations

from mobile_qa.models import AgentAction, ScreenState


class ExplorationMemory:
    """Tracks visited screens, element interaction outcomes, and loop recovery rules."""

    def __init__(self, target_package: str) -> None:
        self.target_package = target_package
        self.visited_screens: dict[str, int] = {}
        self.visited_activities: set[str] = set()
        self.interacted_elements: set[str] = set()
        # Maps (screen_hash, element_signature) -> [attempts, no_change_count]
        self.action_stats: dict[tuple[str, str], list[int]] = {}
        self._canonical_features: dict[str, tuple[str, str, set[str]]] = {}
        self._hash_aliases: dict[str, str] = {}
        self.global_label_counts: dict[str, int] = {}
        self.recent_hashes: list[str] = []
        self.recent_history: list[str] = []
        self.consecutive_no_change: int = 0
        self.consecutive_same_screen: int = 0
        self.last_element_key: tuple[str, str] | None = None
        self.consecutive_same_element: int = 0
        self.consecutive_outside_app: int = 0
        self.last_action_type: str | None = None

    def resolve_canonical_hash(
        self,
        screen: ScreenState,
        similarity_threshold: float = 0.75,
    ) -> str:
        """Merge visually/structurally similar screens (e.g., scrolled variants) via Jaccard."""
        raw_hash = screen.screen_hash
        if not raw_hash:
            return ""
        if raw_hash in self._hash_aliases:
            return self._hash_aliases[raw_hash]

        features = {el.signature_key for el in screen.elements}
        if len(features) >= 3:
            best_hash: str | None = None
            best_sim = 0.0
            for canon_hash, (pkg, act, existing) in self._canonical_features.items():
                if pkg != screen.package_name or act != screen.activity_name:
                    continue
                if len(existing) < 3:
                    continue
                union_size = len(features | existing)
                if union_size == 0:
                    continue
                sim = len(features & existing) / union_size
                if sim >= similarity_threshold and sim > best_sim:
                    best_sim = sim
                    best_hash = canon_hash

            if best_hash is not None:
                self._hash_aliases[raw_hash] = best_hash
                self._canonical_features[best_hash][2].update(features)
                return best_hash

        self._canonical_features[raw_hash] = (
            screen.package_name,
            screen.activity_name,
            set(features),
        )
        self._hash_aliases[raw_hash] = raw_hash
        return raw_hash

    def record_screen(self, screen: ScreenState) -> None:
        """Record an observed screen snapshot in coverage and navigation history."""
        if screen.screen_hash:
            self.visited_screens[screen.screen_hash] = (
                self.visited_screens.get(screen.screen_hash, 0) + 1
            )
            self.recent_hashes.append(screen.screen_hash)
            if len(self.recent_hashes) > 20:
                self.recent_hashes = self.recent_hashes[-20:]

        if screen.package_name == self.target_package and screen.activity_name:
            self.visited_activities.add(screen.activity_name)

    def record_step(
        self,
        step_index: int,
        screen_before: ScreenState,
        action: AgentAction,
        target_element_sig: str | None,
        step_desc: str,
        screen_after: ScreenState,
        ui_changed: bool,
        outcome_note: str | None = None,
        target_label: str | None = None,
    ) -> None:
        """Update interaction statistics, stagnation counters, and step history."""
        if target_label:
            self.global_label_counts[target_label] = (
                self.global_label_counts.get(target_label, 0) + 1
            )
        if target_element_sig:
            self.interacted_elements.add(target_element_sig)
            key = (screen_before.screen_hash, target_element_sig)
            stats = self.action_stats.setdefault(key, [0, 0])
            stats[0] += 1
            if not ui_changed:
                stats[1] += 1
            if key == self.last_element_key:
                self.consecutive_same_element += 1
            else:
                self.last_element_key = key
                self.consecutive_same_element = 1
        else:
            self.last_element_key = None
            self.consecutive_same_element = 0

        if ui_changed:
            self.consecutive_no_change = 0
        else:
            self.consecutive_no_change += 1

        if screen_after.screen_hash == screen_before.screen_hash:
            self.consecutive_same_screen += 1
        else:
            self.consecutive_same_screen = 0

        if screen_after.package_name and screen_after.package_name != self.target_package:
            self.consecutive_outside_app += 1
        else:
            self.consecutive_outside_app = 0

        self.last_action_type = action.action
        outcome = outcome_note if outcome_note is not None else ("UI changed" if ui_changed else "no UI change")
        self.recent_history.append(f"Step {step_index}: {step_desc} -> {outcome}")

    def get_element_markers(self, screen: ScreenState) -> tuple[dict[int, int], set[int]]:
        """Return (tried_counts, blocked_ids) without permanently blocking navigation gatekeepers."""
        tried_counts: dict[int, int] = {}
        blocked: set[int] = set()
        for el in screen.elements:
            key = (screen.screen_hash, el.signature_key)
            stats = self.action_stats.get(key)
            if stats and stats[0] >= 1:
                tried_counts[el.index] = stats[0]
            if (stats and stats[1] >= 2) or (
                self.consecutive_same_element >= 2 and key == self.last_element_key
            ):
                blocked.add(el.index)
        return tried_counts, blocked

    def get_tried_and_blocked_ids(self, screen: ScreenState) -> tuple[set[int], set[int]]:
        """Return (tried_ids, blocked_ids) for elements present on the given screen."""
        tried_counts, blocked = self.get_element_markers(screen)
        return set(tried_counts.keys()), blocked

    def format_explored_summary(self, limit: int = 10) -> list[str]:
        """Return top globally interacted element labels sorted by count."""
        if limit <= 0 or not self.global_label_counts:
            return []
        ordered = sorted(
            self.global_label_counts.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )[:limit]
        return [f"{label} (x{count})" for label, count in ordered]

    def get_recovery_action(self, screen: ScreenState) -> AgentAction | None:
        """Return a deterministic recovery action when a loop or drift is detected."""
        # 1. Left target application
        if screen.package_name and screen.package_name != self.target_package:
            if self.consecutive_outside_app >= 1:
                return AgentAction(
                    action="restart_app",
                    test_category="recovery",
                    rationale=f"Left target app ({screen.package_name}); restarting target app.",
                )
            return AgentAction(
                action="back",
                test_category="recovery",
                rationale=f"Left target app ({screen.package_name}); pressing BACK.",
            )

        # 2. Stagnation: 3+ consecutive steps without UI change
        if self.consecutive_no_change >= 3:
            has_scrollable = any(el.scrollable for el in screen.elements)
            if has_scrollable and self.last_action_type != "swipe":
                return AgentAction(
                    action="swipe",
                    direction="up",
                    test_category="recovery",
                    rationale="No UI change for 3 steps; scrolling down to reveal new elements.",
                )
            if self.last_action_type != "back":
                return AgentAction(
                    action="back",
                    test_category="recovery",
                    rationale="No UI change for 3 steps; pressing BACK to escape stuck state.",
                )
            return AgentAction(
                action="restart_app",
                test_category="recovery",
                rationale="Still stuck after BACK; restarting app to explore another branch.",
            )

        # 2b. Repeated interaction with the exact same element (even if text/content changes)
        if self.consecutive_same_element >= 3:
            if self.last_action_type != "back":
                return AgentAction(
                    action="back",
                    test_category="recovery",
                    rationale="Repeated interaction with the same element 3+ times; pressing BACK.",
                )
            return AgentAction(
                action="restart_app",
                test_category="recovery",
                rationale="Repeated interaction persisted after BACK; restarting app.",
            )

        # 2c. Stuck on the exact same screen hash for 10+ consecutive steps
        if self.consecutive_same_screen >= 10:
            if self.last_action_type != "back":
                return AgentAction(
                    action="back",
                    test_category="recovery",
                    rationale="Stayed on the same screen for 10+ consecutive steps; pressing BACK.",
                )
            return AgentAction(
                action="restart_app",
                test_category="recovery",
                rationale="Still on the same screen after BACK; restarting app.",
            )

        # 3. Ping-pong loop: A -> B -> A -> B
        if len(self.recent_hashes) >= 4:
            a1, b1, a2, b2 = self.recent_hashes[-4:]
            if a1 == a2 and b1 == b2 and a1 != b1:
                if self.last_action_type != "back":
                    return AgentAction(
                        action="back",
                        test_category="recovery",
                        rationale="Detected A->B->A->B ping-pong loop; pressing BACK.",
                    )
                return AgentAction(
                    action="restart_app",
                    test_category="recovery",
                    rationale="Ping-pong loop persisted after BACK; restarting app.",
                )

        return None

    def format_recent_history(self, limit: int = 8) -> list[str]:
        """Return the most recent formatted step history lines."""
        if limit <= 0:
            return []
        return list(self.recent_history[-limit:])

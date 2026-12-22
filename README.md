# Autonomous Mobile QA

An agentic exploration and testing framework for Android applications using `uiautomator2`, `adb`, and Gemini structured outputs.

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

`.env.example` dosyasını `.env` olarak kopyalayıp `GEMINI_API_KEY` değerini girin.

## Hızlı Kullanım (Faz 1)

```powershell
# Bağlı cihazları ve ADB durumunu kontrol et
mobile-qa doctor

# Emülatördeki aktif ekranın sadeleştirilmiş UI ağacını incele
mobile-qa inspect
```

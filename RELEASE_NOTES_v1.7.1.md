# Pocket LLM v1.7.1

Changes since v1.7.0:

- 🧠 **Gemma 4 E2B and E4B:** Corrected model files fix garbled or repeated text in long chats on the GPU. Phones with the old files get a one-time prompt to update.
- 🔁 **Looping replies:** A reply that starts repeating itself is stopped, empty replies show a retry hint, and Gemma uses Google's recommended sampling.
- 🌐 **LAN server:** Upload `.txt` and `.md` files in the web UI, next to PDFs and images.
- 📎 **Attachments:** `.md` files can be picked in the chat, and a compact attachment bar sits above the message box.
- ⚙️ **Settings:** Cleaner Settings and model settings pages; the context warning only shows above your phone's estimated limit.
- 🚩 **Reporting:** Pick a reason when you report a response.
- 📱 **Android 7 to 15:** Fixes crashes on older Android versions and fills the system bars on Android 15+.
- ⬆️ **LiteRT-LM 0.19.1** and stability fixes.

#### ⬇️ [Download the v1.7.1 APK](https://github.com/dineshsoudagar/local-llms-on-android/releases/download/v1.7.1/pocket_llm_v1.7.1.apk) · [All releases](https://github.com/dineshsoudagar/local-llms-on-android/releases)

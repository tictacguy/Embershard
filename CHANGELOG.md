# Changelog

What changed in each release of the Mac app. Releases before 0.1.11 are
described on the [releases page](https://github.com/tictacguy/Embershard/releases).

## 0.1.11

### App

- **New look.** The whole app was redesigned: a clearer sidebar with chat
  search and the active model, a welcome screen whose buttons all work, a
  centered reading column, light and dark mode throughout, and accent colors
  that keep text readable.
- **Arena and Pomme redesigned.** Arena shows the models taking part and puts
  each answer in its own card. Pomme suggests example requests, marks the tools
  that change files with "Asks first", and the confirmation button says exactly
  what it will do, for example "Move to Trash".
- **Clearer errors.** When a reply fails, the error is shown under the message
  with a Try Again button, instead of being mixed into the reply.
- **Hugging Face notice.** The model browser says that searching and
  downloading connect to Hugging Face. You can hide the notice.
- **Safer model management.** Deleting a model asks for confirmation, download
  errors are shown with a Retry button, and the suggested models no longer show
  made-up download and like counts.
- **Accessibility.** VoiceOver labels for icon-only buttons, the message box
  and the context usage indicator, and higher contrast for secondary text.

### Chats

- **Backups and recovery.** Chats are saved atomically. Before the first save
  of each launch, the previous file is copied into a `backups` folder (the five
  most recent copies are kept). If the chat file becomes unreadable, it is set
  aside under a new name and the newest readable backup is loaded instead. A
  single damaged chat or message no longer makes the whole history unreadable.
- **Private files.** The chat folder and its backups are readable only by your
  user account (folders 0700, files 0600). Files written by older versions are
  tightened the first time 0.1.11 starts.

### Engine

- **Tokenizer matches llama.cpp on real text.** Runs of newlines and some
  Unicode characters were split differently from llama.cpp. Token IDs now match
  on the whole wikitext-2 test split and on a multilingual test corpus.
- **Malformed GGUF files are rejected.** A model file with broken metadata now
  fails to load with an error instead of crashing the app or reading past its
  buffers.

### Updating from 0.1.10

0.1.10 shows a banner when 0.1.11 is available. Click Update, then drag the new
version into Applications. The app is not notarized, so macOS may ask you to
confirm it again in System Settings > Privacy & Security > Open Anyway.

If macOS said that 0.1.10 "is damaged and can't be opened", that came from a
packaging fault: the copy of the app inside the .dmg had a broken signature.
The 0.1.11 .dmg keeps the signature intact, so the usual "Open Anyway" step
should work.

### Packaging

- The .dmg keeps the app's signature intact, carries no paths from the build
  machine, and the build now checks both before it finishes.

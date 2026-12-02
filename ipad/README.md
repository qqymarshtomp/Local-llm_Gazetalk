# GazeTalk iPad prototype

The SwiftUI app imports a compatible Gemma 4 E4B GGUF through the Files
picker, loads it locally with llama.cpp and Metal, and streams patient replies
against the current conversation and optional persona card. Persona cards can
be created, selected, and edited in the app.

On a Mac with Xcode, Xcode command-line tools, Git, and CMake installed, run
`bash prepare_framework.sh` from this directory. It fetches the llama.cpp
commit pinned in `llama_commit.txt` and builds the device and simulator
framework slices. Open `Gazetalk.xcodeproj`, select your Apple signing team,
and choose an iPad running iPadOS 17 or later. On the iPad, use **Import GGUF**
to select your model. The app copies it into its local application storage.

The project includes the Swift sources, Xcode settings, and framework build
script. Supply the GGUF separately. The training module outputs a PEFT adapter,
which requires merging with the base model and conversion to a compatible GGUF
before it can be imported here.

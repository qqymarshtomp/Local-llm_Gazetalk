# GazeTalk research code

GazeTalk investigates synthetic English dialogue for a simulated patient with
aphasia and on-device interaction on iPad. This repository contains the research
implementation and build instructions.

| Module | Contents |
| --- | --- |
| [Generation](generation/) | v2 turn-by-turn generator and the local batch workflow with plan preflight |
| [Evaluation](evaluation/) | Patient-text statistics and the visible-dialogue 0–5 rubric used for the four-profile audit |
| [Training](training/) | English completion-only LoRA fine-tuning of Gemma 4 E4B and validation/test evaluation |
| [iPad](ipad/) | SwiftUI prototype with local GGUF inference and editable persona cards |

Each module takes its inputs from the caller. Supply your own fictional persona
definitions, dialogue corpus, training splits, and compatible model files.
The four English profiles are Anomic, Broca, Wernicke, and Global. A simulated
profile and its research scores do not establish clinical validity.

The v2 generator retains its original MIT license. The llama.cpp license is
included with the iPad project. Any model you supply remains subject to its own
terms.

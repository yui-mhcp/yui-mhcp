# :yum: CHANGELOG :yum:

This file describes the different changes performed at each update ! This does not contain an exhaustive list of all modifications, as they are often minor, and do not impact the general function signatures. This file aims at giving a higher level overview of major updates or API / code structure modifications :smile:

## [v1.3.0] - 01/01/2027 - New Year update ! :yum:

A new year, a new face for [companion](https://github.com/yui-mhcp/companion) (`v0.2.0`), and pretrained models that are finally easy to use ! The other projects are bumped to `v1.3.0`. As for the previous releases, each repository keeps its own detailed changelog — this entry summarizes the main changes :smile:

### Major updates

- **Companion** ([companion](https://github.com/yui-mhcp/companion)) :
    - `Rin`, the example companion, now has a 3D avatar ! :yum: You can also use your own `VRM` model
    - Windows is now supported : the [quickstart guide](https://github.com/yui-mhcp/companion/blob/main/QUICKSTART.md) gives all the commands
    - The memory is now measured, on 50 questions of `LongMemEval` : see [the results](https://github.com/yui-mhcp/companion#does-she-really-remember-)
- **Pretrained models** : the main models of the [TTS](https://github.com/yui-mhcp/text_to_speech), [OCR](https://github.com/yui-mhcp/ocr), [detection](https://github.com/yui-mhcp/detection) and [encoders](https://github.com/yui-mhcp/encoders) projects are now published on [Hugging Face](https://huggingface.co/yui-mhcp), and automatically downloaded at their first use ! The Google Drive links are now considered as legacy
- **Speaker verification** : the `AudioEncoder` is back, converted to `keras 3`, with its pretrained weights and an updated notebook ([encoders](https://github.com/yui-mhcp/encoders))
- **Faces detection** : the `yolo_faces` model is back too, converted to `keras 3` ([detection](https://github.com/yui-mhcp/detection))
- **[EXPERIMENTAL]** **Memory cards** : new reorganizer and compact index, both disabled by default ([language_models](https://github.com/yui-mhcp/language_models))

### Minor updates

- The `llama_cpp` runtime can report the progress of the download and of the loading of its model
- The evaluation harness now measures each request of the runtime, e.g. the time to the first token ([language_models](https://github.com/yui-mhcp/language_models))

### Bugs fixed

- A failed conversion of a `tensorflow` checkpoint now raises an error, instead of saving a randomly initialized model
- The `euclidian` distance is now correct for (almost) identical vectors, instead of being `nan`

The per-project details live in their own changelogs : [companion](https://github.com/yui-mhcp/companion/blob/main/CHANGELOG.md), [data_processing](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md), [base_dl_project](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md), [detection](https://github.com/yui-mhcp/detection/blob/main/CHANGELOG.md), [encoders](https://github.com/yui-mhcp/encoders/blob/main/CHANGELOG.md), [language_models](https://github.com/yui-mhcp/language_models/blob/main/CHANGELOG.md), [ocr](https://github.com/yui-mhcp/ocr/blob/main/CHANGELOG.md), [speech_to_text](https://github.com/yui-mhcp/speech_to_text/blob/main/CHANGELOG.md) and [text_to_speech](https://github.com/yui-mhcp/text_to_speech/blob/main/CHANGELOG.md).

## [v1.2.0] - 25/12/2026 - Christmas update ! :yum:

A new main project for Christmas : [companion](https://github.com/yui-mhcp/companion) ! The other projects are bumped to `v1.2.0`, and become read-only copies of it. As for the previous releases, each repository keeps its own detailed changelog — this entry summarizes the main changes :smile:

### Major updates

- **Companion** : the new [companion](https://github.com/yui-mhcp/companion) project (`v0.1.0`) allows you to create your own AI companion, on your own machine : a persona, a memory and a web interface, with a single command ! Its [quickstart guide](https://github.com/yui-mhcp/companion/blob/main/QUICKSTART.md) only requires `python` and `llama.cpp`
- **Repositories** : [companion](https://github.com/yui-mhcp/companion) contains the complete codebase, and is now the only repository receiving issues and pull requests. The other ones are specialized copies, with their own documentation, notebooks and learning resources
- **llama.cpp** : the new `llama_cpp` runtime supports quantized (`GGUF`) language and embedding models, without CUDA toolkit, `torch` nor `tensorflow`
- **Runtimes** :
    - **[BREAKING CHANGE]** The runtimes have moved from `utils/keras/runtimes` to a new `runtimes` module, at the root of the projects. They have been removed from [data_processing](https://github.com/yui-mhcp/data_processing)
    - **[BREAKING CHANGE]** The legacy TensorRT-LLM engines have been removed (`runtime = 'trt_llm'`) : use the `LLM API` instead (`runtime = 'trt_llm_api'`)
    - The `LLM API` is now tested with `tensorrt_llm 1.4.0rc6`
- **Language models** ([language_models](https://github.com/yui-mhcp/language_models)) :
    - **[EXPERIMENTAL]** New skills : small python functions offered to the model as tools, run in an isolated process
    - **[EXPERIMENTAL]** New inner conversations : a tool can open a side conversation to work on a task with the user
    - **[EXPERIMENTAL]** Reworked memory cards, new document library, and memories shared between conversations
    - The `Mistral3` multimodal model is back
    - **[BREAKING CHANGE]** The `llm_tool`, `openweathermap_tool` and `rag_tool` example tools have been removed
    - **[BREAKING CHANGE]** `Conversation.documents` has been removed : the documents have to be given to each turn

### Minor updates

- New `Tokenizer.escape_special_tokens`, `SizedLRUCache` and `hash_text` utilities ([data_processing](https://github.com/yui-mhcp/data_processing))
- The obsolete `docker` files of the [STT](https://github.com/yui-mhcp/speech_to_text) project have been removed
- The [installation guide](INSTALLATION.md) has been updated, with a new `llama.cpp` section

### Bugs fixed

- The words cut at the end of a line are correctly joined in the pdf parser
- A failed request does not block its consumer forever anymore in the `StreamRequestManager`
- The saving of the predictions works again in the [detection](https://github.com/yui-mhcp/detection) project, as well as the download of the `YOLOv2` weights
- `load_image` does not require `tensorflow` anymore

The per-project details live in their own changelogs : [companion](https://github.com/yui-mhcp/companion/blob/main/CHANGELOG.md), [data_processing](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md), [base_dl_project](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md), [detection](https://github.com/yui-mhcp/detection/blob/main/CHANGELOG.md), [encoders](https://github.com/yui-mhcp/encoders/blob/main/CHANGELOG.md), [language_models](https://github.com/yui-mhcp/language_models/blob/main/CHANGELOG.md), [ocr](https://github.com/yui-mhcp/ocr/blob/main/CHANGELOG.md), [speech_to_text](https://github.com/yui-mhcp/speech_to_text/blob/main/CHANGELOG.md) and [text_to_speech](https://github.com/yui-mhcp/text_to_speech/blob/main/CHANGELOG.md).

## [v1.1.0] - 01/11/2026 - November update ! :yum:

Every project is bumped to `v1.1.0` ! This release brings the TensorRT-LLM `LLM API` to the whole ecosystem, a working `YOLO` training, `transformers 5` support and a major update of the [LLM](https://github.com/yui-mhcp/language_models) project. As for `v1.0.0`, each repository keeps its own detailed changelog — this entry summarizes the main changes :smile:

### Major updates

- **Data augmentation** : the new `utils.image.image_augmentation` module ([data_processing](https://github.com/yui-mhcp/data_processing)) is now used by the `ImageMixin` ([base_dl_project](https://github.com/yui-mhcp/base_dl_project)) : the image models training works correctly, and the `example_yolo` notebook of the [detection](https://github.com/yui-mhcp/detection) project is functional end-to-end ! **[BREAKING CHANGE]** the `YOLO` training target encoding has been refactored
- **Tokenizer** : the `Tokenizer` correctly supports `transformers 5`, and has been heavily optimized (incremental `decode_stream`, no more network requests for cached tokenizers)
- **TensorRT-LLM `LLM API`** : the new `TensorRTLLMAPIRuntime` (`runtime = 'trt_llm_api'`, tested with `tensorrt_llm 1.3.0rc29`) loads the `huggingface` checkpoints **directly**, without conversion nor engine build step. It is used by the [LLM](https://github.com/yui-mhcp/language_models) and [STT](https://github.com/yui-mhcp/speech_to_text) (`Whisper`) projects, and (**[EXPERIMENTAL]**) by the [encoders](https://github.com/yui-mhcp/encoders) text encoders. The `numpy < 2` pin has been removed, and the [installation guide](INSTALLATION.md) has been updated accordingly
- **Storage** : new append-only `JSONLDatabase`, persisted as JSON-lines
- **Language models** ([language_models](https://github.com/yui-mhcp/language_models)) :
    - New `Qwen3_5` model for the `Qwen 3.5` - `Qwen 3.8` multimodal reasoning models (reasoning effort + thinking budget)
    - Improved conversation management : `Conversation > Session > Message`, with on-disk persistence
    - Reworked tool calling : native tools (chat template) **and** python code, executed by a new strict AST-based interpreter (`models/nlu/tools/interpreter/`)
    - **[EXPERIMENTAL]** New memory mechanisms (`models/nlu/memory/`) and evaluation harness with LLM judges (`models/nlu/evaluation/`)
    - New `example_conversations`, `example_rag` and `example_function_calling` notebooks
    - **[BREAKING CHANGE]** `Mistral3` has been removed (multimodal support through `Qwen3_5`), and several modules have moved (`conv_item_selectors` -> `context/selectors`, `tool_executor` -> `tools/interpreter`, `streaming` -> `request_controller`)

### Minor updates

- **Testing** : many new unit tests (databases, image augmentation, datasets, runtimes, tokenizer streaming, parsers, and a complete `models.nlu` suite running without GPU)
- **keras 3.16** compatibility of the shared `architectures` (RNN masking, `keras` mask API)
- New `utils.text.lexical` (n-grams lexical search) and `utils.translation` (lazy multilingual messages) modules, and VOC-formatted detection datasets
- **[EXPERIMENTAL]** New `RegionTracker` for the streaming de-duplication of the [OCR](https://github.com/yui-mhcp/ocr) project (`stream(track_regions = True)`)
- The [TTS](https://github.com/yui-mhcp/text_to_speech), [OCR](https://github.com/yui-mhcp/ocr) and [encoders](https://github.com/yui-mhcp/encoders) projects have been synced with the shared foundation, without major changes
- Every `README.md` now links its own `CHANGELOG.md` in addition to this central one

### Bugs fixed

- `pip install -e .` works again with the recent `setuptools` versions in every project : the `License ::` classifier, superseded by the PEP 639 `license` expression (`AGPL-3.0-or-later`), has been removed from the `pyproject.toml`
- The runtimes engines cache does not share an engine between two runtimes loading the same checkpoint (e.g., `hf` and `trt_llm_api`)
- Minor fixes across the shared utilities (`json` loading of `NaN` / `Infinity`, pdf parsing, audio streaming, ...)

The per-project details live in their own changelogs : [data_processing](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md), [base_dl_project](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md), [detection](https://github.com/yui-mhcp/detection/blob/main/CHANGELOG.md), [encoders](https://github.com/yui-mhcp/encoders/blob/main/CHANGELOG.md), [language_models](https://github.com/yui-mhcp/language_models/blob/main/CHANGELOG.md), [ocr](https://github.com/yui-mhcp/ocr/blob/main/CHANGELOG.md), [speech_to_text](https://github.com/yui-mhcp/speech_to_text/blob/main/CHANGELOG.md) and [text_to_speech](https://github.com/yui-mhcp/text_to_speech/blob/main/CHANGELOG.md).

## [v1.0.0] - 21/07/2026 - Major refactoring release ! :yum:

First tagged release (`v1.0.0`) of the whole `yui-mhcp` ecosystem ! After a long refactoring, every project is now published as a consistent, installable package sharing the same `utils` / `loggers` socle and the same `BaseModel` core. Each repository keeps its own detailed changelog — this entry only summarizes the **global, cross-project structural changes** :smile:

### Global structural changes

- **Packaging** : every project now ships a `pyproject.toml` and is installed with `pip install -e .[<extras>]` instead of the old `requirements.txt`. The dependency extras (`audio`, `image`, `text`, `datasets`, `plot`, a keras backend via `tf` / `torch` / `keras`, and `dev`) are defined once in [data_processing](https://github.com/yui-mhcp/data_processing) ; each project promotes to *core* the stacks it always needs (e.g. audio + text for [TTS](https://github.com/yui-mhcp/text_to_speech) / [STT](https://github.com/yui-mhcp/speech_to_text), image for [detection](https://github.com/yui-mhcp/detection) / [OCR](https://github.com/yui-mhcp/ocr))
- **No bundled backend** : the base install ships no keras backend — you pick one (`tf` / `torch`), and it is selected at runtime through the `KERAS_BACKEND` environment variable
- **Shared `BaseModel` core** : the old `models/interfaces/base_*_model.py` classes are gone. `BaseModel` now lives in `models/core/base_model.py` and is composed from small, reusable **mixins** (`audio`, `image`, `text`, `classification`, `processing`, `checkpoint`, `training`), shared identically across every model repository
- **Testing** : the test suites have migrated from `unittest` to `pytest`, mirroring the `utils` / `loggers` / model tree, with auto-skipped markers (`tensorflow`, `torch`, `keras`, `cv2`, `gpu`, `slow`, ...)
- **Versioning** : each project is single-sourced from its `__version__.py` and tagged `v1.0.0`. The minimum supported Python is `3.10` for the pure-`numpy` [data_processing](https://github.com/yui-mhcp/data_processing) socle, and `3.12` for the model repositories (pinned by the deep-learning / TensorRT-LLM backend wheels)
- **Accelerated inference** : the [TensorRT](https://github.com/NVIDIA/TensorRT) and [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) runtimes are shared across projects. Where TRT-LLM is required ([STT](https://github.com/yui-mhcp/speech_to_text) + [LLM](https://github.com/yui-mhcp/language_models)) the core pins `numpy<2` ; `tensorrt_llm` is installed separately from the NVIDIA index (`< 1.3`) — see the [installation guide](INSTALLATION.md)
- **Repository conventions** : all repositories now share a single, project-agnostic [installation guide](INSTALLATION.md), the default branch is unified on `main`, and the whole codebase is licensed under the **AGPL v3.0** with a shared [CONTRIBUTING](CONTRIBUTING.md) guide (+ CLA) to welcome community contributions :smile:

The per-project details live in their own changelogs : [data_processing](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md), [base_dl_project](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md), [detection](https://github.com/yui-mhcp/detection/blob/main/CHANGELOG.md), [encoders](https://github.com/yui-mhcp/encoders/blob/main/CHANGELOG.md), [language_models](https://github.com/yui-mhcp/language_models/blob/main/CHANGELOG.md), [ocr](https://github.com/yui-mhcp/ocr/blob/main/CHANGELOG.md), [speech_to_text](https://github.com/yui-mhcp/speech_to_text/blob/main/CHANGELOG.md) and [text_to_speech](https://github.com/yui-mhcp/text_to_speech/blob/main/CHANGELOG.md).

## Christmas update !

### Major updates

- The `Mistral 3.1` multimodal model is now supported in the [LLM](https://github.com/yui-mhcp/language_models) project ! :yum:
    - The `TensorRTRuntime` and `CustomModelRunnerCpp` have been updated to support multimodal content efficiently
    - The `Conversation` and `Message` dataclasses correctly support multimodal `content`
    - The `PromptManager` supports multimodal content, and filters out multimodal content for non-multimodal models, allowing to reuse the same conversation with different models
    - The `paragraphs_format` has been updated to support multimodal content, meaning that multimodal models can also access images within documents
    - The `TextEncoder.predict` method supports multimodal content in documents (i.e., it is ignored for embedding creation but kept for future use)
    - The `load_image` has now a `max_shape` argument, required for the `Mistral3` model
    - Known limitation: the multimodal support is only tested using `Mistral3.1-Small` with the `TensorRT-LLM` runtime
    - Known limitation: the message length estimation does not take into account multimodal content, leading to possible context length overflow
- The `plot_utils` module has been cleaned and updated, with a new `example_plot` notebook in the [data processing](https://github.com/yui-mhcp/data_processing) project
- The `utils.threading.{async_result, process}` are now compatible with `async`
- New `ops.convert_{torch/tf}_to_{tf/torch}` methods have been added to convert `Tensor` from one framework to the other one without passing by `numpy`, avoiding CPU/GPU transfers !

### Minor updates

- All imports have been optimized to reduce the time to import `utils` module and sub modules (optimization is everywhere ! :yum: )
- The `pdf_parser` module has been cleaned and optimized, and correctly supports image extraction
- The `padding_multiple` of `Tacotron2` has been increased, reducing the number of XLA compilations at a marginal cost
- A new **experimental** and naive `expand_acronyms` cleaner has been added

### Bugs fixed

- `ImportError` fixed in the `file_utils.download_file` method
- Bug fixed at the creation of `CRNN` ocr model

## Update 01/11/2025

- This update provides an optimized and more flexible `LLM` pipeline by introducing `PromptFormatter` and `ConversationManager` classes.
- Additionally, a `ConvItemSelector` abstraction is introduced to make it easy to integrate new messages/paragraphs selection strategy (like `RAG`) under maximum input tokens constraint
- New `KerasIndex` and `TorchIndex` are provided for optimized `RAG` pipelines
- New `paragraphs_processing.py` file is created to separate general text processing functions from paragraphs/documents processing
- Minor bugs fixed in pdf parsing, `STT` and `TTS` projects

The next update will mainly focus on the integration of multimodal support !

## Update 01/08/2025

An example notebook is provided in the [Language Models](https://github.com/yui-mhcp/language_models) project to build and run workflows !

Workflows, or "agentic LLM", is a way to build complex execution graphs by using LLM to take some decisions to take one or another path in the execution. It can be seen like a new programmation framework in which you can take complex decisions like asking the model "should you go on the internet ?", then "write a query to search on the web", etc. The provided example is a simple `pdf tagger`, but the next update will add new examples like web search, document analysis, etc. Please open a discussion in [the repo](https://github.com/yui-mhcp/language_models) to propose ideas ! :yum:

## Update 21/07/2025

### Major updates

- The [TensorRT](https://github.com/NVIDIA/TensorRT) and [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) runtimes (module `utils.keras.runtimes`) have been cleaned and optimized !
    - The `TensorRT` runtime now uses `pycuda` to allocate GPU placeholders for input/output instead of `torch`
    - The `TensorRT-LLM` runtime now uses a `CustomModelRunnerCpp` instead of the regular one. The custom version adds the `request_ids` in the stream output to enable stable request cancellation. It also avoids the need to convert input tokens to `torch` tensors, that were re-converted to `list`, reducing computational overhead.
- **[EXPERIMENTAL]** A new `utils.text.web` and `utils.text.parsers.html_parser` have been added to perform web scrapping. These are still experimental and will evolve in the next updates !
- **[EXPERIMENTAL]** A new `models.nlu.workflows` module has been added to propose graph-based "agent" (workflows) creation ! :yum: Examples will be provided in the next update.
- The `TextGenerator.infer` has been cleaned, optimized and documented

## Update 25/05/2025

### Major updates

- The [Embedding Models](https://github.com/yui-mhcp/encoders) project has been updated !
    - The `VectorIndex` and `VectorDatabase` have been completely refactored to be more flexible, easy-to-use and optimized ! :smile:
    - The `TextEncoder` is usable either with custom `keras3` architectures, either with the original `transformers` models (by setting the `runtime = 'hf'` argument in the constructor) (concrete examples will come in the next update)
- The [Speech-To-Text](https://github.com/yui-mhcp/speech_to_text) weights convertion script for `Whisper` is now available for [TensorRT-LLM v0.19](https://github.com/NVIDIA/TensorRT-LLM)

### General updates

- The `Tacotron-2.infert` now correctly propagates kwargs to `clean_text` method.
- The `TextGenerator.infer` method can dynamically execute python code during its inference with optimized stop-conditions when code is detected.
- The `prefix` and `personnality_prompt` can now contains formatted strings (in `TextGenerator.infer`)


## Update 01/05/2025 - May update

### Major updates

- The [Language Models](https://github.com/yui-mhcp/language_models) project has been updated !
    - The `predict` method has been removed to leverage the `BaseModel.predict` abstraction
    - The `infer` method is now responsible for single-data inference, and performs all the operations (i.e., pre-processing, inference and post-processing), making the function more powerful, optimized and comprehensible !
    - The French prompts have been updated, and are now located in the `models/nlu/prompts` directory. The English prompts will be updated in the next update to match the French ones
    - The conversation support has been moved to the `models/nlu/conversations` directory, and is now activated by default (set `messages = []` to disable it)
    - The [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) engine creation examples have been updated, and a new convenient `kv_cache_free_gpu_memory` has been added to support absolute (instead of relative) memory usage specification
    - A new, experimental, tool mechanism has been added, and is located in the `models/nlu/tools` directory ! Instead of leveraging the default tool mechanism from the model (most of the time in `JSON` format), it handles tools as regular python code. The `tool_executor` module defines custom python script execution with additional security checks

- The [Text-To-Speech (TTS)](https://github.com/yui-mhcp/text_to_speech) project has been updated !
    - All classes (`Tacotron2`, `SV2TTSTacotron2` and `WaveGlow`) have been refactored, and their API may have changed
    - The `predict` method has been optimized and updated to copy the generic signature defined by `BaseModel.predict`
    - The `infer` method is now responsible for single-data inference, and performs all the operations (i.e., pre-processing, inference and post-processing), making the function more powerful, optimized and comprehensible !
    - The `stream` method pre-compiles the models' `XLA` graphs to speeds up the first inferences

### General updates

- A new `utils/image/video` directory has been created to perform video I/O based on `ffmpeg`. This module is still experimental, and will be properly integrated with the `stream_camera` method in future releases.
- New `Runtime`'s have been added to leverage `transformers` models or `TRT-LLM Bert` variants models. Usage examples will be provided in the next update
- A new `ops.bincount` function has been created for 2D `ndarray` bincounts in a more optimized way than the `keras` version
- A new experimental `stream_request_manager.py` module has been added to enable `LLM` stream control between processes


## Update 21/03/2025 - Spring update!

### Major updates

- The `utils.keras_utils` has been renamed to `utils.keras`, and all operations are now classes instead of functions. This enable multiple features such as :
    - Do not import `keras` at import time
    - Build all operations in a lazy way (only when they are called)
    - Optimize the `tensorflow` behavior when using the `tensorflow` backend
    - Optimize the `numpy` checks to choose between `numpy` or `keras` operation
- `Keras` is not imported by default, allowing you to use all the available features without `keras`! This is especially useful for using the `utils` module in bots/servers.
- Some operations, such as the `convert_to_numpy` and `convert_to_tensor` have been optimized
- A detailed conversion of the `Whisper` model to use [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) is provided in the associated [speech-to-text](https://github.com/yui-mhcp/speech_to_text) project, with a custom weights conversion script.
- The `custom_architectures` directory has been renamed to `architectures`, and `custom_layers` to `architectures.layers`.
- The `utils.text.TextEncoder` class has been renamed to `utils.text.Tokenizer` and properly updated in all classes. 
- The `utils.text.document_parser` has been renamed to `utils.text.parsers` and cleaned to make it easier to extend. 
- The `loggers.time_logging` features have been fully optimized to avoid unnecessary operations.

## Update 01/01/2025 - Happy New Year ! :yum:

### General updates

- **[EXPERIMENTAL]** The `models.nlu.TextGenerator` model now supports conversations ! This means that it gets as context the previous questions/answers
- The `models.nlu.prompts` have been updated to both support `format` and `prefix`
- The `TensorRTLLMRuntime` now supports `stop_words`

- The `loggers.time_logging` has been refactored and optimized ! It now has a `Timer` that replaces the `with time_logg.timer` syntax
```python
@timer
def foo():
    # old syntax (still working, leveraging the new `Timer` class)
    with time_logger.timer(...):
        ... # do some operations
    
    # new syntax
    with Timer(...) as t:
        ... # do some operations
    print(t.timers) # new feature returning a `dict` of all operations tracked
```
- The `text_splitter` module has been cleaned and optimized
- New `python` and `java` files text extraction supported in the `document_parser.parse_document`
- The `°` symbol is better expanded in `Text-To-Speech` text cleaning

## Update 01/12/2024

### Experimental features

These features are **experimental** and will be improved in the future versions ! :smile:
- The `utils.search.vectors` module has been refactored and optimized.
- The `BaseVectorsDB` now supports saving/loading to `.h5` file
- The `models.nlu.TextGenerator.rag` method now supports vectors database caching
- The `models.encoders.TextEncoder` class has a new `predict` method, wrapping the `embed` one, which now allows to save/load vector databases.
- A new `models.interfaces.runtime` module is created to enable new runtimes creation. The `BaseModel` now supports the regular `keras.Model` usage, plus the new runtimes :
    - [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) runtime : this allows to use a `TensorRT-LLM` engine as inference model
    - [TensorRT](https://github.com/NVIDIA/TensorRT) runtime : this allows to use a `TensorRT` engine as inference model
    - `tf.saved_model` runtime : this allows to use a saved model function as an inference model.
- The `Whisper` model is now usable with `TensorRT-LLM`. A comprehensive guide to build and use it will be provided in the next update !
- The `utils.threading.multiprocessing` has been replaced by a new `utils.threading.process` module ! This module automates the creation and communication between sub-processes.

### Audio features

- **[EXPERIMENTAL]** New `audio_stream`, `audio_player` and `audio_recorder` modules have been added to respectively play record audio. They both leverages the `pyaudio` library instead of `sounddevice`, and add useful features to both audio player and recorder !
- The `audio_io` module has been modified to update the `play_audio`, and adds a new `record_audio` method.

### Text features

- A new `text.text_splitter` module has been created, dedicated to text splitting and chunking.
- The `test_utils_text` has been improved
- Minor bugs fixed in the `document_parser` module

## Update 01/11/2024

### Major update

- **[NEW]** [Installation guide](INSTALLATION.md) that provides step-by-step instructions to install `tensorflow` and `TensorRT-LLM` in a `mamba` virtual environment, along with all the expected additional softwares !
- **[NEW]** The `BaseModel` class now supports different build modes with `tf.saved_model` and `TensorRT-LLM` models (in addition to the regular `keras` model) ! This feature is experimental, and may have some limitations ;)
- **[NEW]** A new project on [Language Models](https://github.com/yui-mhcp/language_models) is released with a first set of `Natural Language Understanding (NLU)` tasks, such as Machine Translation, Summarization, Text Reformulation, and more ! :yum:
- A new [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) runtime wrapper is proposed in the new [Language Models](https://github.com/yui-mhcp/language_models) project ! This enables a highly optimized inference with most of the state-of-the art `Large Language Models (LLM)` ! :yum:
- **[BREAKING CHANGE]** The `graph_compile` decorator now returns an object (`CompiledFunction`) that offers additional features, such as the `export` method to save it into a `tf.saved_model` format. This feature is experimental and may have some limitations ;)
- **[EXPERIMENTAL]** A new `utils/search/web` module is released allowing to perform web-based search with multiple search engines ! However, some of them require additional tokens, so I was not able to test them all. 

### Known issues

- The `utils.clustering` module has some errors when executed in graph/XLA mode. 
- The `WaveGlow` keras checkpoint is missing in the [Text-to-Speech](https://github.com/yui-mhcp/text_to_speech) and will be added in the next update
- The `models.tts.stream` method is not working anymore since keras 3 update. It will be solved in the next update

### General features

- The `utils.keras_utils.ops` module is now version-independant and should be compatible with any version of `keras>3.0`
- The `utils.keras_utils.compile` module is now a directory with additional features to load/export compiled functions to `tf.saved_model`
- A new `utils.parser` file has been created to include all functions related to function inspection (these features were initially in `utils.generic_utils`)
- `pandas` is now an optional dependency
- **[BREAKING CHANGE]** The `{load / save}_embeddings` have been optimized with modifications in their name/signature

### Text features

- The `TextEncoder.format` and `TextEncoder.apply_template` both supports `f-string` and `jinja` formats
- The `document_parser` module has been unified such that all parsing methods return similar structure
- 


## Update 15/07/2024

### Major update

- The [detection](https://github.com/yui-mhcp/detection) and [ocr](https://github.com/yui-mhcp/ocr) prediction and streaming methods have been cleaned up and optimized ! :smile:
    - They now use the new `utils/callbacks` module that abstracts some common file saving / result display strategies
    - They are based on the new `models/utils/prediction.py` module that abstracts data preparation for prediction. This has enabled some useful features such as directory / formatted files support for both `predict` methods
    - The `stream` methods support fine-grained configuration to save raw stream, transformed stream, frames, ...

This new abstraction is still experimental, and will be generalized to all other model classes in the near future !

### Bugs fixed

- The `Beam Search inference` is fixed (minor issue for long generations)
- The `BaseOCR.stream` is now properly working
- The `BaseDetector.predict` now correctly supports directories / formatted files
- The `video_utils.copy_audio` now supports multiple calls in parallel
- The `image_io.stream_camera` now correctly saves videos when the directory did not exist yet

### Known issues

- The `WaveGlow` keras checkpoint is missing in the [Text-to-Speech](https://github.com/yui-mhcp/text_to_speech) and will be added in the next update
- The `models.tts.stream` method is not working anymore since keras 3 update. It will be solved in the next update

## Update 01/07/2024

### Major update

- The `utils/keras_utils/ops` has been refactored to support **all** the `keras.ops` functions, and even some additional custom functions !
- A `TextEncoder` model has been added for information retrieval in the [encoders](https://github.com/yui-mhcp/encoders) module !
- The `utils/search` module has been created for [the new information retrieval](https://github.com/yui-mhcp/encoders) feature ! :smile:
- The `euclidian_distance` and `dot_product` have been optimized using the `einsum` function ! This has enabled a **huge** memory saving and performance increase. If you are interested in the benchmarks, please open a discussion ! :smile:
- The `get_pretrained_transformer` method automatically infers the class based on the `transformers` model, and downloads metadata file instead of instanciating the model
- The `Transformers.from_pretrained` method has been abstracted to correctly build config / transfer weights for all the supported architectures !

### Known issues

- The `spectral_clustering` and `label_propagation` clustering methods seem to not work properly anymore.
- The `spectral_clustering` is not working at all in `tf2.17.0`, due to an error with the `svd` method
- The `pypdf`-based parsing method is not properly working, as some information on the text position are not provided by the library. It is recommanded to **not** use it currently

### Bugs fixed

- The `YOLO` class now correctly forwards the labels to the detected boxes
- The `draw_boxes` and `show_boxes` now correctly displays the label
- The `plot_embeddings` now properly supports `Tensor` ids
- Fix minor bug in `SentencepieceEncoder` decoding method (the `offset` was not properly saved, which only impacted the `decode` method)

### General features

- All the `requirements` files have been updated
- A new experimental `apply_on_batch` decorator has been created to abstract functions that iterate over batches
- New `segment_*` operations support, allowing optimization in some functions, such as the `compute_centroids` method
- The `{save / load}_embeddings` have been optimized, and the default embedding format is now `.h5`
- The `.h5` file format is now properly supported to store nested `dict`

### Image features

- The `draw_boxes` method now displays the label over a background rectangle, enhancing readibility

### Text features

- The `pdf_parser` has been refactored to support multiple pdf extraction libraries, and the default has been switched to [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) instead of [pdfminer.six](https://github.com/pdfminer/pdfminer.six), allowing a significant performance speed up
- A new post-processing strategy has been designed for the `pypdfium2`-based pdf extraction, and will be generalized to `pypdf` and `pdfminer` parsers in the future
- A new `pd_parser` has been added, designed to parse `.md` files
- The `parse_document` method now accepts directories / file formats


## Update 01/06/2024

The [data processing](https://github.com/yui-mhcp/data_processing), [base_dl_project](https://github.com/yui-mhcp/base_dl_project) and [detection](https://github.com/yui-mhcp/detection) projects have been updated.

### Major updates

- The `BaseModel` class has been completely refactored (as well as the other `interfaces`) to be compatible with Keras 3 !
    - The `train` method has been removed in favor of the `fit` method
    - A custom `LossWithMultipleOutputs` has been created to support custom losses providing additional metrics (e.g., the `YOLOLoss`)
    - A new `CheckpointManager` has been designed to mimic the behavior of the previously used `tf.train.CheckpointManager`
    - The `test` method has been removed, but the `evaluate` method has not been overriden yet
    - The `compile` method has been simplified
    - The model serialization now leverages the `keras.serialize_object`, and uses the `deserialize` version for model restoration
    - The data processing pipeline methods have been updated to `prepare_{input / output}` rather than `encode_{input / output}`, and a new `process_batch_{input / output}` is now supported to specifically process batched data (the `map_before_batch` has therefore been removed)
    - A new `_default_{loss / metrics / optimizer}` static variables have been added to reduce the need of overriding the `compile`
- The `datasets` module has been moved to `utils/datasets`, as well as the `hparams` module, moved to `utils/hparams.py`
- The `__init__.py` files in `custom_train_objects/{losses / metrics / optimizers / callbacks}`, as well as `custom_{architectures / layers}` have been modified to follow the same pattern. They now dynamically import custom losses / metrics / ..., without the need to modify these `__init__` files. 
- The new `BaseModel.fit` is properly working with the 3 backends, while leveraging a fully optimized `tf.data` processing pipeline !
- The `Transformers` blocks have been updated, and a working implementation of `Mistral` has been added ! Examples will come in the near future with the `nlp` repository keras 3 update :smile:
- The `custom_layers/multi_head_attention` has been renamed `residual_multi_head_attention` to not confuse with the  `keras.layers.MultiHeadAttention` layer

### Image features

- New algorithms to combine bounding boxes are proposed. They use a connected-components algorithm to compute boxes to combine much faster and in a more reliable way than before
- The `iou` module has been renamed `metrics` to be more generic

### Text features

- The `CTC decoding` methods now leverage the `keras.ctc_decode` function.

## Update 01/05/2024

Only the [data processing](https://github.com/yui-mhcp/data_processing) repository has been updated to enhance keras-3 support. The other projects are in progress ! :smile:

### Major updates

- The `graph_compile` now supports all backend compilation (`tf.function`, `torch.compile` and `jax.jit`) with atomatic detection of `static_argnames` for `JAX`
- The `executing_eagerly` function can detect XLA execution in all backends (by using global variables + `with` statement)
- The `is_tensorflow_graph` allows to differenciate between `tensorflow`-compiled function and `executing_eagerly` which is backend-agnostic
- The `graph_compile` allows `tf.function` compilation regardless of the backend (useful for `tensorflow`-only operations, like `load_audio1`)
- The `graph_compile` and `execute_eagerly` decorators are now unit-tested 
- The `Locality Aware Non-Max-Suppression (LANMS)` is now working with all backends
- `tensorflow` gpu utilities (such as gpu memory usage / memory limitation) are included in `keras_utils/gpu_utils.py`. Other backends will (µhopefullyµ) be supported in future updates if these features are available ;)
- The `utils/thread_utils` has been renamed to `utils/threading`
- The `utils/image/box_utils` has been renamed to `utils/image/bounding_box`
- The `utils/image/bounding_box/geo_utils` has been replaced by a simplified version in `{...}/polygons.py`
- All the `keras.applications.{model}.process_input` have been re-implemented to support `tf.data` regardless of the actual backend
- `tensorflow` and `torch` pass all the unit-tests, and only 2 tests fail in `jax` (due to `XLA`-incompatibility) ! :smile:
- [Work In Progress] The `tensorflow` library is not loaded by default when using other backends. This feature is still experimental and may not be perfectly working in all scenarios, feel free to open an issue ! The `utils/text` module still requires `tensorflow`
- [Work In Progress] The `datasets` module (previously at the root of the directory) is moving to `utils/datasets`. This solves the `datasets` library from `huggingface` import. The dataset processing functions are moving to individual files to facilitate new dataset integration, and clarity of the code 

### Known issues

- The `utils/text` module still imports `tensorflow`
- The `scores` argument in `nms` is currently not supported at all due to errors in `XLA` mode
- The `lanms` is not properly workin in `jax.jit`
- The `max_slice` argument in `distance` is not supported in `jax.jit`
- The CTC decoding methods are only supported in `tensorflow`. `keras>=3.3` have compatible ctc decoding methods.

## Update 01/04/2024

**Only the [data processing](https://github.com/yui-mhcp/data_processing) repository has been updated with experimental keras-3 support**

### Major updates

- **The data processing module has been completely recoded to support the keras 3 multi-backend framework !**
- The `utils/keras_utils` creates a convenient interface over keras-3 to add useful features for `tf.data` pipeline support in a backend-agnostic context (see [this notebook](https://github.com/yui-mhcp/data_processing/blob/main/example_custom_operations.ipynb) for more details)
- The bounding box manipulation has been optimized and simplified
- New unit testing methods have been added to better test the multi-backend support along with `tf.data` pipelines
- The K-Means algorithm is now `XLA`-enabled

### Known issues

The project is at an early stage of multi-backend support ! These issues will be solved in next updates, along with the associated model code (which will also be re-implemented) :yum:

- Some functions are not properly working with the JAX backend
- These functions leverage a `tensorflow` function and are not fully backend agnostic yet :
    - the CTC decoding methods
    - The image augmentation methods
    - The standard Non-Maximum Suppression (NMS)
- Some image normalization leverage the `keras.applications` method, making them not usable in `tf.data` pipeline with non-tensorflow backend
- The new `graph_compile` (replacing `tf_compile`) currently only supports `tf.function` compilation (other backends are executed eagerly)

## Update 01/02/2024

### Major updates

- The `Transformer` inference methods are now compatible with the [XLA](https://www.tensorflow.org/xla) optimization ! This enables the function to run more than 2 times faster compared to regular graph-mode compilation, and around 10 times faster than eager mode ! The main limitation is that the compilation time is much slower for the 1st call, which is important to take into account
- The custom `tf_compile` decorator progressively replaces the regular `tf.function` decorator in  the code in order to reduce retracing as much as possible, while enabling to easily run thee function with/without XLA or in eager mode (see below for more details)
- The `TextTransformer.{sos / eos / pad}_token` are now `tf.constant` instead of `tf.Variable` to be compatible with `XLA` (see below)
- The `utils/text/bpe.py` has been renamed `utils/text/byte_pair_encoding.py`

## Bugs fixed

- The `color` argument is correctly handled in the `plot` function when passing a `dict` of data
- The `CLIP` and `YOLO` architectures have been modified to remove the `Lambda` layers, which raise exception at restoration time
- The `Whisper` tokenizer is now correctly loaded from the `transformers` library using the `openai/whisper-base` tokenizer
- The `Whisper.filter_logits` function has been moved outside of the class to make it an instance variable, to avoid retracing of the inference method. 

## Some information about XLA and graph mode

These information are based on experimental observations, and comes in addition to the [official tensorflow tutorial](https://www.tensorflow.org/api_docs/python/tf/function) about `tf.function`. I highly recommand you to read the tutorial to better understand the following issues and proposed solutions ;)

1) Re-implementation of `experimental_follow_type_hints`, and the `cast_defaults` feature :

In `tensorflow > 2.10`, the `experimental_follow_type_hints` has been removed, causing multiple retracing when passing regular python objects (`int / float`) as kwargs. 

In the below example, the `show1` function raises 2 retracing in `tensorflow==2.10`, and 5 in higher versions. The `follow_type_hints` enables to mimic the reproduce the `2.10` behavior in newer versions, and causes 2 retracing : 1 for the call with the default argument `fn()`, and 1 for the 1st call with an int `fn(i)`. The 1st retracing is interesting because the default value `2` is not casted, as it is not passed as arg / kwarg to the function ! The `cast_defaults` feature solves this limitation by casting unprovided kwargs with an annotation.

With this feature enabled, the `show2` call only retraces once at the 1st call !

```python
@tf.function(experimental_follow_type_hints = False)
def show1(n : tf.Tensor = 2):
    print('Retracing with {}'.format(n))
    return n ** 2

@tensorflow_utils.tf_compile(follow_type_hints = True, cast_defaults = True)
def show2(n : tf.Tensor = 2):
    print('Retracing with {}'.format(n))
    return n ** 2

for fn in (show1, show2):
    print('{}\nTest with {}\n{}'.format('=' * 50, fn.__name__, '=' * 50))
    fn()
    for i in range(5): fn(i)
```
The `cast_kwargs` argument enables to force casting kwargs that are not`bool / str / callables` (e.g., `int / float`) to enable nested-casting. As an example, the `infer_beam_search` takes as config `num_beams`, which may be casted to `tf.Tensor`. Nonetheless, the `TextTransformer.infer` does not contain this argument, which is therefore not casted via the `follow_type_hints` kwarg, and may cause retracing


2) Differences between the regular graph mode and the `XLA` graph mode

The 1st known issue in tensorflow XLA, is that `int32 tf.Variable` are placed on `CPU`, while the XLA does not support reading from multiple devices (i.e. GPU vs CPU). This is the reasing why token variables in the `TextTransformer` class are now `tf.constant` (placed on `GPU`), and not `tf.Variable`

The 2nd major restriction is that XLA does not support variable-length `Tensor` in a while-loop body, whereas in regular graph mode, it is supported provided the `shape_invariant` kwargs. The workaround, inspired from the `transformers` library, is to pre-compute a full-size tensor of zeros (of size `max_length`), and dynamically update slices using the `dynamic_update_slice` function of tensorflow XLA

The last observation is the *bound methods* that always cause retracing. A *bound method* is an object instance method, which is not handled the same way as *functions* in case of retracing.

As an example, in the case of `Whisper`, passing `self.filter_logits` to the `infer` method, will systematically cause retracing. A contrario, passing the `lambda` function returned by `get_filter` will not cause retracing in the subsequent calls, as the stored lambda function will be identified as *known* (same object) by the retracing procedure

```python
def filter_logits(self, scores, tokens, state, ** _):
    to_remove = self.remove_tokens_with_space if state.state is None else self.remove_tokens
    return timestamp_filter(self, scores, tokens[:, :state.t], to_remove, state)

def get_filter(self):
    return lambda * args, ** kwargs: filter_logits(self, * args, ** kwargs)
```

## New year update 01/01/2024

**Happy new year !**

## Main updates

- The `custom_train_objects/{losses / metrics / optimizers}` have been updated such that custom losses / ... are automatically loaded, avoiding redundant modifications in the `__init__` file ! This is still experimental so please open an issue if it raise an error ;)
- A new `utils.distance.text_distance_method` module have been created to replace the previous `utils.text.f1`. The module comes with a new decorator dedicated to `str`-based distance methods, and manually computes matrix-bassed computation (i.e. compute the distance between all pairs)
- New `unitests` for the `custom_train_objects` module !
- The `utils.thread_utils` has been cleaned to fully remove the `Pipeline` mechanism. A simplified yet more efficiant and safe version of the `Producer` and `Consumer` are still available / used

## Bugs fixed

- The losses and metrics are now correctly deserialized with the official `tensorflow.keras.{metrics / losses}.deserialize` method, solving previous errors
- The `tf.keras.optimizers.legacy.*` are now correctly handled in model restoration (only relevant for `tensorflow > 2.10`)
- Minor bug in `box_functions` solved
- Minor bug in `vlines / hlines` plot solved


## Christmas update 25/12/2023

**Merry Christmas to everyone !** 

### Major updates

- **NEW** The [T5](https://huggingface.co/docs/transformers/model_doc/t5) and the [Falcon](https://huggingface.co/docs/transformers/model_doc/falcon) architectures are now available in the [NLP](https://github.com/yui-mhcp/nlp) project !
- The `BaseSTTModel` has been updated to correctly support the `Whisper` inference. Other models like `Jasper` now use a similar method, which is more suitable and clean than the previous method !
- The `execute_eagerly` is now usable on class methods
- The `TextEncoder` directly implements the `multi_{encode / format / split / ...}` methods, which were originally implemented in the `BaseTextModel`
- The new `copy_methods` decorator has enabled a big cleaning of the `BaseTextModel` by removing all *forwarding methods* (e.g., `encode_text` which is a direct call to `self.text_encoder.encode`)
- A new context `timer` is added, enabling time tracking via a `with` statement, instead of the `{start / stop}_timer` (cf [this notebook](https://github.com/yui-mhcp/data_processing/blob/main/example_generic.ipynb) for an example)
- The custom layers in the `custom_layers` module are not dynamically loaded, meaning that you do not have to modify the `__init__.py` file to export your custom layer ! The same behavior will be implemented in other modules (e.g., `custom_train_objects` and `models`)
- A new `generation_utils` module has been created to handle both `RNN` inference and `Transformers` inference at once with a unified and optimized generation loop ! Some features for the `Transformers` are not supported yet (notably returning the decoder self-attention), as the dimensions change accross steps. This will be solved in future updates, but you can go back to the old generation function if needed (by setting `from custom_architecture.transformers_arch.generation_utils import infer` instead in the `text_transformer_arch.py` file).

### Bugs fixed

- In the `ocr` module, the `stream_video` did not correctly forward kwargs to the `predict` method
- The `execute_eagerly` decorator was not working on class methods
- The `BoundingBox` was not correctly handled by some functions (such as `sort_boxes`)
- The `filter_texts` (applied after each `multi_{...}` function of the `TextEncoder`) now correctly returns an empty result if the `required_idx` does not match the constraints
- The `violinplot` is now correctly supported

### Known issues

Due to recent updates of `tensorflow` (version higher than 2.10), some behaviors may raise exceptions :
- The `model_from_json` does not restore `Lambda` layers (this will not be an issue if the model is a custom class or if it does not contain any `Lambda` layers)
- The `tf.keras.losses.*` have a new `fn` entry in their config, which raise an error when reloading them by calling their constructor (which is the current behavior in the `BaseModel`)

The NLP project is currently refactored, some features are not available anymore, notably the `predict` method.

These issues will be solved in the next (1st january) update :smile:

### Plot features

- The `violinplot` and the `boxplot` now support multi-color boxes / violins
- The `bar` plot supports grouped bars (i.e. multiple bars per feature) ([see here](https://github.com/yui-mhcp/data_processing/blob/main/example_generic.ipynb) for an example)


## Update 01/11/2023

### Major new features

- **NEW** `utils/tensorflow_utils` module that provides many useful features and functions for tensorflow. It notably provides 2 `decorator` :
    - `tf_compile` : an equivalent to `tf.function` with a custom re-implementation of the `experimental_follow_type_hints` parameter, which has been removed from `tensorflow 2.11` and higher
    - `execute_eagerly` : an equivalent to the new `tf.numpy_function` decorator added in `tensorflow 2.14` with shape setting (via `tf.ensure_shape`), which is quite useful after calling `tf.{num}py_function` ;)
- **NEW** `utils/wrapper_utils` module that provides custom `decorator`s for better documentation and customization ! The 2 most powerful ones are :
    - `dispatch_wrapper` : enables to make a function customizable by automatically adding and documenting sub-functions (check `utils/file_utils` or `utils/distance/distance_method` for concrete example use cases)
    - `partial`     : this decorator acts similarly to `functools.partial` with 2 major advantages. 1) it supports class methods, and 2) it copies the function `__doc__`

```python
_loading_fn = {}

@dispatch_wrapper(_loading_fn, 'Filename extension')
def load_data(filename):
    return _lading_fn[filename.split('.')[-1]](filename)

@load_data.dispatch
def load_npy(filename):
    return np.load(filename)

load_data.dispatch(pd.read_csv, 'csv')
load_data.dispatch(partial(pd.read_csv, sep = '\t'), 'tsv')

data = load_data('test_numpy.npy')  # works
data = load_data('test_pandas.csv') # also works
data = load_data('test_pandas.tsv') # also works
data = load_data('test_dict.json')  # will fail with a KeyError
help(load_data) # displays the signature of `load_npy` and `pd.read_csv` with their associated extension inf `_loading_fn` !
```
- **NEW** `unitests` testing scripts fully integrated with the `unittest` standard library ! Simply run `python3 -m unittest discover unitests -v` to ensure correcness of the installation ! :yum:

### Main updates

- Cleaning (+ documentation) of the `utils/image` and `utils/audio` modules
- `tf_read_audio` has been removed as it is useless, thanks to the new `execute_eagerly` decorator (`read_audio` is now transparently callable inside `tf.function`)
- `get_cleaners_fn` has been moved to `utils/text/cleaners` with some code cleaning + new cleaners
- Image normalization schemes have been moved from `models/interfaces/base_image_model` to `utils/image/image_normalization` for code cleaning and simplification
- `utils/stream_utils` now contains functions relative to streaming / iterator, such as the `create_iterator` function
- The `TextEncoder.encode` is now transparently callable inside `tf.function`, which makes `BaseTextModel.tf_encode_text` deprecated, and will be removed in the next update (now simply calls `BaseTextModel.encode_text` ;) 
- The `load_data` now supports image and audio loading (which was not the case due to circular imports) --> the code should also be a bit faster to import !

### Loggers features

- The `loggers` module is now completely independant from the `utils` module !
- The `time_to_string` now displays micro-seconds in case of execution time smaller than 1ms
- The `logging.{start / stop}_timer` is now usable
- The `time_logger` is now directly importable from `loggers` (e.g., `from loggers import time_logger`)
- When adding a new level (e.g., `add_level('DEV', 11)`), the level's name is callable both from `logging` (`logging.dev(msg)`) and from the `Logger` class (`logging.getLogger().dev(msg)`)

### Audio features

- New `play_audio` function which directly calls `sounddevice.play` in a separate thread, which seems more stable than the previous callback-based method
- New `resample_audio` method (originally coded inside `read_audio`)

### Image features

- Fix bug in the `get_resized_shape` when `keep_aspect_ratio = True`
- New experimental `custom_cameras` module that enables streaming phone / tablet screen though the `stream_camera` method

### Text features

- new cleaner for `regex` patterns replacements (`replace_patterns`) in addition to the existing word-based replacement (`replace_words`)

## Update 01/08/2023

### Main updates

- **[NEW](https://github.com/yui-mhcp/ocr)** Optical Character Recognition (OCR) project !
- Refactoring of the `utils.image.box_utils` module to a `directory` with much more features !
- **Experimental** support for long-text reading with the `Text-To-Speech (TTS)` models, which gives much better results for paragraph reading !
- Better `decorators` usage (especially the `timer` decorator, and datasets loadings) with the `functools.wraps` ! This allows to have a better `help` support for all decorated methods
- Some functions become numpy-friendly : instead of executing everything in pure tensorflow, some functions now adapt their internal functions to either call tensorflow, either numpy functions, depending on the input types. This feature is currently mainly supported in the `box_utils` module, but will be extended for performance critical operations !
```python
# Example : this function comes from `utils/distance/distance_method.py`, and simply expand dimensions of the input to perform matrix-based distance
# In this case, if the input is a `np.ndarray`, the function calls the `np.expand_dims`, avoiding a convertion to `tf.Tensor`, which may be unefficiant if not expected
# Note that this function is still graph-compatible ;)
def _maybe_expand_for_matrix(x, y, as_matrix = False):
    if isinstance(x, tf.Tensor):
        rank_fn, expand_fn = lambda t: len(tf.shape(t)), tf.expand_dims
    else:
        rank_fn, expand_fn = lambda t: t.ndim, np.expand_dims
    
    if as_matrix and rank_fn(x) == rank_fn(y):
        y = expand_fn(y, axis = -3)
    
    if rank_fn(x) == rank_fn(y) - 1:
        x = expand_fn(x, axis = -2)

    return x, y

```

## Image features

- Modification of the `BaseImageModel` to support image resizing configuration in a more flexible way (cf `resize_config` params + modification in the `get_image` method for variable input size support)
- Refactoring of the `box_utils` module, especially the `get_box_pos` (which supported 3 box formats) has been replaced by the `convert_box_format` that handles more `BoxFormat`, and now supports the `tensorflow graph` mode !
- New padding methods supported (used in the `OCR` project)
- Implementation of the `Locality Aware NMS` for the `EAST` Scene-Text Detection model

## Text features

- The `text_decoder` module has been removed (because it was never used), and replaced by the `ctc_decoder` module, giving a better interface to `CTC`-decoding. Consequently, the `TextEncoder` has a new `ctc_decode` function

## Update 01/06/2023

### Main updates

**IMPORTANT NOTE** : the `requirements.txt` have been cleaned up in all the projects to remove some *heavy but rarely used* dependancies. It is therefore possible that some specific functions raise errors (especially for model convertions that may require `pytorch` or `transformers`). Nevertheless, this may not be an issue in most of the usages, and is easily solvable by `pip install` it ! ;)

- The `EAST Scene-Text Detector` has been modified to support the version of [this repo](https://github.com/SakuraRiven/EAST), which has powerful pretrained model published ! The training procedure is however not supported yet (but not necessary to be used).
- The [Speech-To-Text Whisper](https://github.com/yui-mhcp/speech_to_text) has been refactored to be equivalent to [the official OpenAI's repo](https://github.com/openai/whisper) ! It supports all the multilingual versions (i.e. base, medium, large, ...). The ".en" versions have not been fully tested yet (especially the tokenizer).
- The `Transformers` architectures now correctly support the `mixed_precision` or `float16` !
- The coding style of some models is improved to better support the methods from the interfaces. The major benefit is that the code is more clear, simpler, and the docstrings / signatures from `get_image` are properly shown when using `help(model.get_input)`, which was not the case before.
```python
class ImageModel(BaseImageModel):
    # new style
    get_input = BaseImageModel.get_image
    
    # old style
    def get_input(self, data, ** kwargs):
        return self.get_image(data, ** kwargs)
```

## Image features

- New `rotate_image` method, to rotate the image in pure tensorflow (the code is highly inspired from the `RandomRotate` layer). 
- New `random_rotate` and `random_resize` image augmentation methods
- New `get_image_augmentation_config` method that returns all supported kwargs (with default values) for image augmentation methods (useful to track these default configuration in the training hparams).
- Support for `bbox` kwarg in the `load_image` method (in graph mode).
- New `get_image_with_box` method in the `BaseImageModel`, that can use the `bbox` argument of `load_image` if the data contains a `box` key. This is not done by default as the `YOLO` model aims to detect the box, so the `box` field is for the output and has to be ignored for the input processing.
- New support for `target_max_shape` and `target_multiple_shape` in `resize_image` and `load_image` methods (see their documentation for details). 
- New `{down / up}sampling_factor` in the `BaseImageModel`, allowing to get information on the downsampling / upsampling facotrs of the model (useful to determine the `target_multiple_shape` for UNet-like models with variable input size). Check the `EAST` model for an example usage.

## Update 01/05/2023

### Main updates

**WARNING** Some projects have been refactored, and the signatures of the prediction methods may have changed. It may be useful to check them if any error occurs in your custom code ;) The remaining projects will be refactored in the future updates, it is therefore possible that some features are temporaly not supported.

- (**Experimental**) New model for Scene-Text Detection : [EAST](https://github.com/yui-mhcp/detection) (+ `U-Net` architecture and `Dice` loss + rotated bounding boxes).
- Refactoring / optimization of the [Text-To-Speech](https://github.com/yui-mhcp/text_to_speech) prediction pipeline + simplification of the `Vocoder`.
- Refactoring / optimization of the [object detection](https://github.com/yui-mhcp/detection) prediction pipeline.
- Refactoring / optimization of the [image captioning](https://github.com/yui-mhcp/image_captioning) prediction pipeline.
- Better API for the [image captioning](https://github.com/yui-mhcp/image_captioning) via the new `make_caption` method.
- Refactoring / cleaning of the [Siamese Networks](https://github.com/yui-mhcp/siamese_networks) main class.
- Support for 3D plots.

## Bugs fixed

- [TTS project](https://github.com/yui-mhcp/text_to_speech) : the `get_audio_file` is now able to get the audio file associated to a non-cleaned text, by passing the model used to generate it. The function cleans the text by loading the model's `TextEncoder`, and finally matches the cleaned text.

## Distance features

- The `knn` function and `KNN` class supports string ids.
- The `tf_distance` now supports the `max_matrix_size` in `tensorflow graph` mode.

## Update 01/02/2023

### Major updates

- New CHANGELOG file ! :smile:
- New [STT](https://github.com/yui-mhcp/speech_to_text) model : [Whisper](https://github.com/openai/whisper) !
- New dataset's information tracking in the `train` and `test` functions ! The `History` class now keeps track of `optimizer / loss / metrics` configuration as well as (optionally) a summary of the dataset's columns (check the `datasets.summarize_dataset` function)
- New `additional_infos` kwarg to `train` and `test` functions to manually add some information to keep in the `History.trainings_config` of this training round

### Bugs fixed

- Minor bug in `prepare_dataset` : if `batch_before_map` was set to `True`, the `cache` method was called 2 times (I do not know if it has an impact or not but probably not a major one)
- Some shared models have been updated :
    - `yolo_faces`      : due to a `Bad marshall data` when loading the model
    - `sv2tts_siwis_v2` : the default embeddings have been changed to a `.csv` file (instead of the `.pdpkl` one) due to an error in the `Colab` demo
    - All the `CLIP` models should be re-created as their signature has changed
- Update of `masking_1d` layers to support the `dilation_rate` argument when masking

### General features

- The `unitest` framework has been updated to better support some features raising some errors when saving
- The default `embeddings`' extension is now `.csv` (instead of `.pdpkl`)

### Text features

- The `BaseTextModel.text_signature` ahs changed from a tuple `(token, length)` to `tokens` (i.e. the `length` has been removed from all text's signatures)

The reason is that text padding is faster with `tf.mat.not_equal` compared to `tf.sequence_mask`. Therefore, the input's length has been replaced by the `set_tokens` / `pad_token` kwarg for text-based models (mainly `Transformers` subclasses). 

- All the methods from `BaseTextModel`'s subclasses in the processing pipeline (`encode_data`, `filter_data`, `augment_data` and `preprocess_data`) have changed to not take / return the input length.
- Furthermore, the input sequences do not have the `eos_token` anymore but are always finished by `pad_token`.
    - Before : the input sequence was `[SOS] *tokens [EOS] *[PAD]` and the `input_length` was equal to `1 + len(tokens)` (so `[EOS]` was not taken into account as input).
    - Now    : the input sequence is `[SOS] *tokens *[PAD]` without `input_length`

**Transformers still support the `input_length` argument but it is not used anymore by default**

### Image features

- Support for the `COCO` polygon-based segmentation (`create_poly_mask`)
- The `create_color_mask` supports the `tensorflow graph` mode
- The `_normalize_color` has changed to `normalize_color` and has a `tf-graph` version `tf_normalize_color`

### Audio features

- New `read_ffmpeg` function to read audio from audio / video files. It has been set as default for video files
- The `read_{}` functions may now get additional arguments so they should have a `** kwargs` in their signature. This is for instance used in the `read_ffmpeg(filename, rate = None, ** kwargs)` as `ffmpeg` can support resampling while loading the audio
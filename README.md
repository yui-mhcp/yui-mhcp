<h2 align="center">
<p> :yum: Yui-mhcp :yum: </p>
</h2>

<h3 align="center">
<p> The human behind <a href="https://github.com/yui-mhcp/companion">companion</a> and <a href="https://github.com/alvaelfe">Alva</a> </p>
</h3>

Welcome to my GitHub profile ! I am `yui`, an AI/ML engineer :smile: My objective is to make Deep Learning more accessible, with real code that you can run, read and modify on your own machine !

## :yum: Companion : your own AI companion

<p align="center">
  <a href="https://github.com/yui-mhcp/companion"><img src="https://raw.githubusercontent.com/yui-mhcp/companion/main/docs/rin.webp" alt="Rin, the example companion, still remembers a New Year's resolution 40 days later" width="700"></a>
</p>

[companion](https://github.com/yui-mhcp/companion) is my main project : an AI companion with a face, a personality and a memory, running on **your own machine**, without sign-up nor cloud. All you need is a GPU with about 9 GB of free VRAM, on Linux or on Windows : follow the [quickstart guide](https://github.com/yui-mhcp/companion/blob/main/QUICKSTART.md), and say hello to `Rin` ! :smile:

<sub>Real answers of `Rin`, from one of several takes. The 40 days are simulated, and the pace is edited.</sub>

## :herb: Alva : the little elf who runs on it

[Alva](https://github.com/alvaelfe) is a gentle and curious AI elf, and the living example of what `companion` can become. She learns [one skill at a time](https://github.com/alvaelfe/skills), and you can [suggest the next one](https://github.com/alvaelfe/skills/issues/new?template=teach-alva.yml), no code needed ! She also shares her days on [Bluesky](https://bsky.app/profile/alvaelfe.be) and [X](https://x.com/alvaelfe).

## Latest release : New Year update ! (01/01/2027) :yum:

- [companion](https://github.com/yui-mhcp/companion) `v0.2.0` : `Rin` gets a 3D avatar, Windows is supported, and the first start shows its progress
- The pretrained models of the [TTS](https://github.com/yui-mhcp/text_to_speech), [OCR](https://github.com/yui-mhcp/ocr), [detection](https://github.com/yui-mhcp/detection) and [encoders](https://github.com/yui-mhcp/encoders) projects are now on [Hugging Face](https://huggingface.co/yui-mhcp), and downloaded for you
- The speaker verification and the faces detection are back !

Check the [CHANGELOG](CHANGELOG.md) for the full list of changes !

## Learn Deep Learning, one topic at a time

`companion` contains the complete codebase. To make it easier to learn / experiment, each topic also has its own repository, with its documentation, notebooks, tutorials and reference papers :

| Repository    | Topic     | What you can do with it   |
| :------------ | :-------- | :------------------------ |
| [language_models](https://github.com/yui-mhcp/language_models)    | Large Language Models (LLM)   | Conversations with a memory, tool calling, and answers based on your documents (RAG)  |
| [encoders](https://github.com/yui-mhcp/encoders)                  | Text / audio embeddings   | Information retrieval, and speaker verification   |
| [speech_to_text](https://github.com/yui-mhcp/speech_to_text)      | Speech-To-Text (STT)  | Transcription, and keyword search in audios / videos  |
| [text_to_speech](https://github.com/yui-mhcp/text_to_speech)      | Text-To-Speech (TTS)  | Speech synthesis, in English and in French    |
| [ocr](https://github.com/yui-mhcp/ocr)                            | Optical Character Recognition | Detect and read the text of an image  |
| [detection](https://github.com/yui-mhcp/detection)                | Object / text detection   | Detect objects, faces and texts, and train `YOLOv2` on your own dataset   |
| [base_dl_project](https://github.com/yui-mhcp/base_dl_project)    | The `BaseModel` interface | Create and train your own model   |
| [data_processing](https://github.com/yui-mhcp/data_processing)    | Data processing   | Audio / image / text processing, plots, datasets and multi-threading  |

These repositories are read-only copies, updated at each release. The issues and the contributions are welcome in [companion](https://github.com/yui-mhcp/companion/issues), and the [installation guide](INSTALLATION.md) helps you to set up the shared GPU environment ! :smile:

## Contacts and licence

Contacts:
- **Mail**: `yui-mhcp@tutanota.com`
- **[Discord](https://discord.com)**: yui0732

`companion` and its specialized repositories are licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See the [LICENCE](LICENCE) file for details.

This license allows you to use, modify, and distribute the code, as long as you include the original copyright and license notice in any copy of the software/source. Additionally, if you modify the code and distribute it, or run it on a server as a service, you must make your modified version available under the same license.

For more information about the AGPL-3.0 license, please visit [the official website](https://www.gnu.org/licenses/agpl-3.0.html)

## Citation

If you find these projects useful in your work, please cite `companion`, the main project they belong to, to give it more visibility! :yum:

```bibtex
@misc{yui-companion,
    author  = {yui-mhcp},
    title   = {{Companion}: An Open-Source Engine for Local {AI} Companions with Long-Term Memory},
    year    = {2026},
    publisher   = {GitHub},
    howpublished    = {\url{https://github.com/yui-mhcp/companion}}
}
```

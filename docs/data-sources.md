# Data sources and scope

| Experiment | Source | Published evidence |
| --- | --- | --- |
| Hindi adaptation | [FLEURS `hi_in`](https://huggingface.co/datasets/google/fleurs), CC BY 4.0. See [Conneau et al.](https://arxiv.org/abs/2205.12446). | Aggregate metrics, the pinned dataset and model revisions, and training and validation curves. |
| Child-speech benchmark | [PraDigi ReadNet](https://huggingface.co/datasets/PrathamOrgAI/ReadNet), publisher-listed CC BY-NC 4.0. The paragraph and story manifests cover Hindi and Marathi. | Aggregate metrics for 24 clips per language. The downloader makes a local research sample. ReadNet audio, URLs and utterance-level results stay in the local working directory. |
| Prompting and queue tests | Purpose-written English and Hindi reading examples rendered using local synthetic voices. | Created text, detector events and queue measurements. |
| Score-reliability audit | Seeded simulated labels and observations, five language labels and 125 simulated speakers. | Generated Markdown and JSON reports. |
| Narration case studies | Independent consumer-education and documentary work. | Aggregate production receipts and a small independent timing demonstration. |

The child-speech evaluation checks recognition on the sampled public recordings. The public manifests used here supply audio and transcription but do not expose the speaker and field metadata needed for an age- or device-stratified child-speech evaluation. The synthetic audit demonstrates the release procedure for a future labeled dataset. See the [field and annotation protocol](../projects/offline-reading/field_protocol.md).

Checkpoints remain attributed to their publishers. [Vakyansh Hindi wav2vec2](https://huggingface.co/Harveenchadha/vakyansh-wav2vec2-hindi-him-4200) · [OpenAI Whisper Tiny](https://huggingface.co/openai/whisper-tiny) · [CTranslate2 Whisper Tiny](https://huggingface.co/Systran/faster-whisper-tiny) · [MLX Whisper large-v3-turbo](https://huggingface.co/mlx-community/whisper-large-v3-turbo).

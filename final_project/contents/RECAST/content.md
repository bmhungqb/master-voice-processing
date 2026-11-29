# Overview

# Idea
Using decoder state of a pretrained ASR Encoder-Decoder as query to retrieve related keywords. Only top-K keywords are integrated into the prompt for Whisper or speech LLM. This is a common retrieve-then-bias apporach, but instead of using hypothesis-based matching, this method directly filtering on the representations of the text-audio.

# Architecture
The figure final_project/contents/RECAST/figures/TV4_D1_RECASE_pipeline.png
Caption: a) Training, Train a retrieval model with contrastive loss to align keyword-level audio and text representations in a shared embedding space. (b) Indexing - Encoded token-level keyword embeddings are stored in index for efficient similarity search. (c) Inference - At each decoding step, token-level KNN matches are performed using the audio embedding, and continuos token spans forming keywords are extracted and ranked based on similarity.

## Novelty.
1) Apply the contrastive learning to present the text and audio embedding in a shared space.
2) Token-level cross-modal alignment & tracking: Instead of matching whole words at once, RECAST aligns subword-level decoder states with contextualized keyword token embeddings
2) General ability: The model well perfomed on the outside dataset (despite only trained on the LibriSpeech)
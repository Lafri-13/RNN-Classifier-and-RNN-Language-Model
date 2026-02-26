# RNN-Classifier-and-RNN-Language-Model

**Part 1: RNN Classifier for Binary Classification**

  * The task was to predict whether a fixed-length sequence is followed by a vowel or a consonant.
  * Both Bi-directional LSTM and Bi-directional GRU models were implemented and trained.
  * The GRU model implementation utilizes a bidirectional Gated Recurrent Unit (GRU) and includes an Embedding Layer, Fully Connected (FC) Layer, and a Dropout Layer (0.3).
  * The average accuracy over 10 runs was 74.96% for Bi-directional LSTM and 75.30% for Bi-directional GRU.
  * The Bi-directional GRU was selected as more suitable for consonant-vowel classification due to its simplicity, efficiency, shorter training time, and comparable or better accuracy on this task, which involves relatively short sequences.

**Context Size and Performance (Part 1, Question 02)**

  * Larger context sizes (20 and 15) resulted in better and more stable performance.
  * Context size 20 (default) showed a smooth, steady decrease in loss and high, stable accuracy (76.200% accuracy).
  * Context size 15 was identified as a good trade-off between performance and computational efficiency (50.200% accuracy).
  * Context sizes of 10 and 5 led to unstable accuracy and significant performance degradation (47.600% and 46.700% accuracy, respectively).

**Part 2: RNN Language Model**

  * An `RNNLanguageModel` was implemented using a PyTorch neural network module with an Embedding Layer, RNN Layer, and Decoder Layer.
  * The model with a Sequence length of 30, hidden dimensions of 128, and embedding dimensions of 50 achieved the best performance.
  * The best results for the RNN model were a Log Probability of -822.560063, an Average Log Probability of -1.648417, and a Perplexity of 5.198743. This showed a significant improvement over the initial UniformLanguageModel, which had a log probability of -1644, an average log probability of -3.296, and a perplexity of 27.

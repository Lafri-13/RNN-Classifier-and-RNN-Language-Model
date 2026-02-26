# models.py

import numpy as np
import collections
import torch
import torch.nn as nn
import torch.optim as optim
from numpy.ma.core import indices
from sympy.physics.quantum.density import entropy
from torch.utils.data import DataLoader, TensorDataset
from torchgen.utils import context
import matplotlib.pyplot as plt
import matplotlib
import torch.nn.functional as F


#####################
# MODELS FOR PART 1 #
#####################

class ConsonantVowelClassifier(object):
    def predict(self, context):
        """
        :param context:
        :return: 1 if vowel, 0 if consonant
        """
        raise Exception("Only implemented in subclasses")


class FrequencyBasedClassifier(ConsonantVowelClassifier):
    """
    Classifier based on the last letter before the space. If it has occurred with more consonants than vowels,
    classify as consonant, otherwise as vowel.
    """
    def __init__(self, consonant_counts, vowel_counts):
        self.consonant_counts = consonant_counts
        self.vowel_counts = vowel_counts

    def predict(self, context):
        # Look two back to find the letter before the space
        if self.consonant_counts[context[-1]] > self.vowel_counts[context[-1]]:
            return 0
        else:
            return 1


class RNNClassifier(nn.Module):
    # Class RNN inherits from nn.Module
    '''
    1. input_size - number of input features
    2. vocab index - map character to index
    3. hidden_size - number of hidden layers of GRU
    4. embedding_size - number of embedding layers of GRU
    5. num_layers - number of GRU layers
    '''
    def __init__(self, input_size, vocab_index, hidden_size=100, embedding_size=50, num_layers=2):
        super(RNNClassifier, self).__init__()

        # creating to access in the model
        self.hidden_size = hidden_size
        self.vocab_index = vocab_index
        self.num_layers = num_layers

        # adding a dropout layer to prevent overfitting with a probability of 0.3
        self.dropout = nn.Dropout(p=0.3)

        # creating embedding layer to indices to vectors in the size of 50(changes)
        self.embedding = nn.Embedding(input_size, embedding_size)

        # maps the output with 2 classes to define the fully connected output
        # Multiplied hidden size by 2 because used a bidirectional GRU
        self.fc = nn.Linear(hidden_size * 2, 2)

        # creating a bidirectional GRU
        # taking embedding as input which has embedding size (number of)
        # processes the input size units as the first dimension batches
        self.gru = nn.GRU(input_size=embedding_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, bidirectional=True)

    # forward passing the model indices as input
    def forward(self, input):

        # converting indices to embeddings
        embedded = self.embedding(input)

        # initializing hidden states for gru to zeros
        h0 = torch.zeros(self.num_layers * 2, input.size(0), self.hidden_size).to(input.device)

        # passes the embedded output
        # out - all hidden states
        # hidden - last hidden state
        out, hidden = self.gru(embedded, h0)

        # bidirectional gru contains last hidden state from forward[-2] and backward[-1]
        # combining both directions into single vector using dim = 1
        hidden_cat = torch.cat((hidden[-2], hidden[-1]), dim=1)

        # output applying dropout to hidden cat to pass it through fully connected layer
        output = self.fc(self.dropout(hidden_cat))
        return output

    def predict(self, context):

        # converting the characters to tensor indices
        indices = torch.tensor([self.vocab_index.index_of(char) for char in context], dtype=torch.long).unsqueeze(0)

        # Disabling the gradient calculation to speed up logical thinking
        with torch.no_grad():

            # runs the forward pass on the input to get the output
            output = self.forward(indices)

            # predicting the class 0 or 1 by taking the index of maximum logit in output
            # argmax will return a tensor of shape
            # item - extracts the  scalar value from the tensor
            prediction = torch.argmax(output, dim=1).item()
        return prediction

def train_frequency_based_classifier(cons_exs, vowel_exs):
    consonant_counts = collections.Counter()
    vowel_counts = collections.Counter()
    for ex in cons_exs:
        consonant_counts[ex[-1]] += 1
    for ex in vowel_exs:
        vowel_counts[ex[-1]] += 1
    return FrequencyBasedClassifier(consonant_counts, vowel_counts)


def train_rnn_classifier(args, train_cons_exs, train_vowel_exs, dev_cons_exs, dev_vowel_exs, vocab_index):
    '''

    batch size - divides the data set into 32 (chang it as per requirement)

    '''
    # hyperparameters
    epochs = 20
    learning_rate = 0.001
    batch_size = 64
    vocab_size = len(vocab_index)

    # initializing the model
    model = RNNClassifier(vocab_size, vocab_index)

    # defining cross entropy loss to measure performance
    entropy_loss = nn.CrossEntropyLoss()

    # adam optimizer with learning rate
    # adam - updates the weight and biases by computing gradients and adjusts the parameters to minimize loss
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Preparing data by combining datas and labelling as 0s and 1s
    context_size = 20
    train_data = [(ex,0) for ex in train_cons_exs] + [(ex,1) for ex in train_vowel_exs]
    dev_data = [(ex,0) for ex in dev_cons_exs] +  [(ex,1) for ex in dev_vowel_exs]

    # converting to tensors and create data loaders
    '''
    char - each character of context
    label - 0 or 1
    vocab_index.index_of(char) - changing char to index {a:1, b:2 .....}
    underscore - removes the label part of the tuple {1,2 .....} 
    TensorDataset - combines the tensor datas
    torch.tensor - changes normal tuple to matrix type data from [[1,2,3], [4,5,6]]
    DataLoaders - splits the data and makes mini batches and can be shuffled
    '''

    train_indices = [[vocab_index.index_of(char) for char in context[:context_size]] for context, _ in train_data]
    train_labels = [label for _, label in train_data]
    train_dataset = TensorDataset(torch.tensor(train_indices, dtype=torch.long), torch.tensor(train_labels))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    dev_indices = [[vocab_index.index_of(char) for char in context[:context_size]] for context, _ in dev_data]
    dev_labels = [label for _, label in dev_data]
    dev_dataset = TensorDataset(torch.tensor(dev_indices, dtype=torch.long), torch.tensor(dev_labels))
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size)

    # Initializing the list for plots
    loss_history = []
    accuracy_history = []

    # Training loop
    for epoch in range(epochs):

        # initializing the loss
        total_loss = 0
        model.train()

        # Training data for training
        for indices_batch, labels_batch in train_loader:

            # making the previous gradient zero..(to avoid summing up the previous gradients)
            optimizer.zero_grad()

            # forward propagation - feeding the input to get predictions
            outputs = model(indices_batch)
            # calculating the differences between prediction and true labels
            loss = entropy_loss(outputs, labels_batch)

            # adding the loss for the current batch
            total_loss += loss.item()

            # backpropagation - suggests(prepares) a new gradient weights and biases to optimizer
            loss.backward()

            # adjusts and updates the weights and biases
            optimizer.step()

        # Record average loss for this epoch
        avg_loss = total_loss / len(train_loader)
        loss_history.append(avg_loss)  # Append loss to loss_history
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss}")

        # initializing correct predictions to zero
        correct = 0
        model.eval()

        # disable the gradients before testing
        with torch.no_grad():
            for indices_batch, labels_batch in dev_loader:
                outputs = model(indices_batch)

                # selects the index with the maximum score in the predicted label
                prediction = outputs.argmax(dim=1)

                # comparing the predicted label and sums the count of correct prediction
                correct += prediction.eq(labels_batch).sum().item()

        accuracy = correct / len(dev_data)
        accuracy_history.append(accuracy)

    if len(loss_history) != epochs or len(accuracy_history) != epochs:
        print("Error: Mismatch in recorded data length!")
    else:
        # Plot the trends
        matplotlib.use('Agg')

        # Plot the trends
        plt.figure(figsize=(12, 6))

        # Loss Plot
        plt.subplot(1, 2, 1)
        plt.plot(range(1, epochs + 1), loss_history, label="Training Loss", color="blue")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Loss Trend")
        plt.legend()

        # Accuracy Plot
        plt.subplot(1, 2, 2)
        plt.plot(range(1, epochs + 1), accuracy_history, label="Dev Set Accuracy", color="green")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Accuracy Trend")
        plt.legend()

        # Adjust layout and save the plot
        plt.tight_layout()
        plt.savefig("context_size_20_plot.png")
        print("Plot saved for context size",context_size)

    #print(f"Dev Set Accuracy: {accuracy * 100:.2f}%")
    print("contexts size =",context_size)
    return model

    # python lm_classifier.py --model RNN

#####################
# MODELS FOR PART 2 #
#####################


class LanguageModel(object):

    def get_log_prob_single(self, next_char, context):
        """
        Scores one character following the given context. That is, returns
        log P(next_char | context)
        The log should be base e
        :param next_char:
        :param context: a single character to score
        :return:
        """
        raise Exception("Only implemented in subclasses")


    def get_log_prob_sequence(self, next_chars, context):
        """
        Scores a bunch of characters following context. That is, returns
        log P(nc1, nc2, nc3, ... | context) = log P(nc1 | context) + log P(nc2 | context, nc1), ...
        The log should be base e
        :param next_chars:
        :param context:
        :return:
        """
        raise Exception("Only implemented in subclasses")


class UniformLanguageModel(LanguageModel):
    def __init__(self, voc_size):
        self.voc_size = voc_size

    def get_log_prob_single(self, next_char, context):
        return np.log(1.0/self.voc_size)

    def get_log_prob_sequence(self, next_chars, context):
        return np.log(1.0/self.voc_size) * len(next_chars)


class RNNLanguageModel(nn.Module,LanguageModel):
    def __init__(self, model_emb, hid_dim, vocab_index):
        super(RNNLanguageModel, self).__init__()
        self.vocab_index = vocab_index
        self.vocab_size = len(vocab_index)
        self.embedding_dim = model_emb  # Embedding dimension
        self.hidden_dim = hid_dim  # Hidden dimension

        # Embedding layer
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim)

        # RNN layer
        self.rnn = nn.RNN(self.embedding_dim, self.hidden_dim, batch_first=True)

        # Decoder layer
        self.decoder = nn.Linear(self.hidden_dim, self.vocab_size)

        # forwad propogation inorder to predict the next

    def forward(self, input_seq, hidden_state=None):
        embedded = self.embedding(input_seq)
        output, hidden_state = self.rnn(embedded, hidden_state)
        logits = self.decoder(output)
        return logits, hidden_state

    # probability of the next predcted character
    def get_log_prob_single(self, next_char, context):
        #into indices
        context_tensor = torch.tensor([self.vocab_index.index_of(c) for c in context], dtype=torch.long).unsqueeze(0)
        next_char_tensor = torch.tensor([self.vocab_index.index_of(next_char)], dtype=torch.long)

        # Forward pass through the model
        with torch.no_grad():
            logits, _ = self.forward(context_tensor)
            log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
            log_prob = log_probs[0, next_char_tensor].item()

        return log_prob

    # using the get_log_prob_single to get the probability of the next sequence
    def get_log_prob_sequence(self, next_chars, context):
        log_prob = 0.0
        current_context = list(context)

        for next_char in next_chars:
            log_prob += self.get_log_prob_single(next_char, current_context)
            current_context.append(next_char)

        return log_prob


def train_lm(args, train_text, dev_text, vocab_index):
    """
    :param args: command-line args, passed through here for your convenience
    :param train_text: train text as a sequence of characters
    :param dev_text: dev texts as a sequence of characters
    :param vocab_index: an Indexer of the character vocabulary (27 characters)
    :return: an RNNLanguageModel instance trained on the given data
    """
    # Hyperparameters
    embedding_dim = 50
    hidden_dim = 128
    num_epochs = 10
    learning_rate = 0.001
    chunk_size = 30

    # Initialize model, loss function, and optimizer
    model = RNNLanguageModel(embedding_dim, hidden_dim, vocab_index)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # converting train and text data to indices
    train_indices = torch.tensor([vocab_index.index_of(c) for c in train_text], dtype=torch.long)
    dev_indices = torch.tensor([vocab_index.index_of(c) for c in dev_text], dtype=torch.long)

    train_losses = []
    dev_losses = []

    for epoch in range(num_epochs):
        # strating model train mode
        model.train()

        # setting all values to zero
        hidden_state = None
        epoch_train_loss = 0.0
        count = 0

        # training process as chunks=20
        for i in range(0, len(train_indices) - chunk_size, chunk_size):
            chunk = train_indices[i:i + chunk_size]
            inputs = chunk[:-1].unsqueeze(0)
            targets = chunk[1:].unsqueeze(0)

            # zeroing
            optimizer.zero_grad()
            logits, hidden_state = model(inputs, hidden_state)
            hidden_state = hidden_state.detach()

            # computint the loss fro backpropagation
            loss = criterion(logits.squeeze(0), targets.squeeze(0))
            loss.backward()
            optimizer.step()

            # keeping track of the loss per epoch
            epoch_train_loss += loss.item()
            count += 1

        avg_train_loss = epoch_train_loss / count
        train_losses.append(avg_train_loss)

        model.eval()

        # evaluation on testing data
        with torch.no_grad():
            dev_chunk = dev_indices[:chunk_size]
            dev_inputs = dev_chunk[:-1].unsqueeze(0)
            dev_targets = dev_chunk[1:].unsqueeze(0)
            dev_logits, _ = model(dev_inputs)
            dev_loss = criterion(dev_logits.squeeze(0), dev_targets.squeeze(0))
            dev_losses.append(dev_loss.item())

        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {avg_train_loss:.4f}, Dev Loss: {dev_loss.item():.4f}")


    plt.figure(figsize=(10, 6))
    plt.plot(range(1, num_epochs + 1), train_losses, label='Training Loss', marker='o')
    plt.plot(range(1, num_epochs + 1), dev_losses, label='Dev Loss', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Dev Loss by Epoch')
    plt.legend()
    plt.grid()
    plt.savefig('lm_loss_plot.png')
    plt.show()
    print("lm_loss_plot.png Saved")

    # python lm.py --model RNN

    return model


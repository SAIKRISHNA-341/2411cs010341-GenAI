# Task 2: Show how RNN and LSTM process the memory of a paragraph (needs: numpy, pandas)
import numpy as np  # numpy does the matrix calculations
import pandas as pd  # pandas builds and prints the tables

paragraph = "Deep learning is powerful. It learns patterns from data. Memory helps it understand text."  # input text
words = paragraph.lower().replace(".", "").split()  # lower case, remove full stops, split into words
vocab = sorted(set(words))  # list of unique words
word_to_id = {word: i for i, word in enumerate(vocab)}  # give every word a number

rng = np.random.default_rng(42)  # random generator with a fixed seed for repeatable results
E, H = 5, 4  # E = size of a word vector, H = size of the memory
embedding = rng.standard_normal((len(vocab), E))  # one random vector for each word


def sigmoid(z):  # activation that gives values between 0 and 1
    return 1 / (1 + np.exp(-z))  # sigmoid formula


def weight():  # helper that creates one weight matrix
    return rng.standard_normal((H, H + E)) * 0.5  # it acts on [old hidden state, current word]


Wr = weight()  # RNN weight matrix
Wf, Wi, Wc, Wo = weight(), weight(), weight(), weight()  # LSTM weights: forget, input, candidate, output

h_rnn = np.zeros(H)  # RNN memory starts empty
h = np.zeros(H)  # LSTM short-term memory (hidden state) starts empty
C = np.zeros(H)  # LSTM long-term memory (cell state) starts empty
rnn_rows, lstm_rows = [], []  # lists that will hold the table rows

for step, word in enumerate(words, start=1):  # read the paragraph one word at a time
    x = embedding[word_to_id[word]]  # vector of the current word

    old_rnn = h_rnn  # remember the previous RNN memory
    h_rnn = np.tanh(Wr @ np.concatenate([old_rnn, x]))  # new memory = tanh(W * [old memory, word])
    rnn_rows.append([step, word, old_rnn.mean(), h_rnn.mean(), np.abs(h_rnn - old_rnn).mean()])  # store RNN row

    z = np.concatenate([h, x])  # join old hidden state and current word
    f = sigmoid(Wf @ z)  # forget gate: how much old memory to keep
    i = sigmoid(Wi @ z)  # input gate: how much new information to add
    c_new = np.tanh(Wc @ z)  # candidate memory: the new information itself
    old_C = C  # remember the previous cell state
    C = f * old_C + i * c_new  # update long-term memory
    o = sigmoid(Wo @ z)  # output gate: how much memory to show
    h = o * np.tanh(C)  # new short-term memory
    lstm_rows.append([step, word, f.mean(), i.mean(), c_new.mean(), old_C.mean(), C.mean(), o.mean(), h.mean()])  # store row

rnn_table = pd.DataFrame(rnn_rows, columns=["Step", "Word", "Old memory", "New memory", "Change"])  # RNN table
lstm_table = pd.DataFrame(lstm_rows, columns=["Step", "Word", "Forget", "Input", "Candidate", "Old C", "New C", "Output", "Hidden h"])  # LSTM table

print("RNN memory table (each value is the average of 4 memory units)")  # heading
print(rnn_table.round(3).to_string(index=False))  # print the RNN table
print("\nLSTM memory table (each value is the average of 4 memory units)")  # heading
print(lstm_table.round(3).to_string(index=False))  # print the LSTM table
print("\nFinal RNN memory:", h_rnn.round(3))  # summary of the paragraph held by the RNN
print("Final LSTM cell state:", C.round(3))  # summary of the paragraph held by the LSTM
rnn_table.to_csv("rnn_memory.csv", index=False)  # save the RNN table
lstm_table.to_csv("lstm_memory.csv", index=False)  # save the LSTM table

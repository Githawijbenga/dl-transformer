from data_trf import load_imdb, load_xor, load_imdb_synth
import torch
from torch import nn
import torch.nn.functional as F
import random
import optuna
    

class NeuralNetwork(nn.Module):
    def __init__(self, vocabulary_size, num_cls, embedding_size=300, pool='mean'):
        super().__init__()
        self.pool = pool
        self.embedding = nn.Embedding(vocabulary_size, embedding_size)
        self.out = nn.Linear(embedding_size, num_cls)

    def forward(self, x):
        x = self.embedding(x)

        if self.pool == 'mean':
            x = x.mean(dim=1)
        elif self.pool =='select':
            x = x[:,0,:]
        elif self.pool == 'max':
            x = x.max(dim=1)[0]

        logits = self.out(x)

        return logits

class SelfAttention(nn.Module):
    def __init__(
            self, 
            vocabulary_size, 
            num_cls, 
            embedding_size=300, 
            pool='max',
            scaled=False, 
            layers=False,
            multi=False,
            heads=6,
            pos_emb=False,
            seq_length=256,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.embedding = nn.Embedding(vocabulary_size, embedding_size)

        # Q8: Add position embeddings to input embeddings
        self.pos_emb = pos_emb
        if pos_emb:
            self.pos_embedding = nn.Embedding(seq_length, embedding_size)

        self.scaled = scaled  # Q6.1
        self.pool = pool
        
        # Q6.2: passing input embeddings through 3 different linear layers (K, Q, V)
        self.layers = layers
        if layers:
            self.k = nn.Linear(embedding_size, embedding_size)
            self.q = nn.Linear(embedding_size, embedding_size)
            self.v = nn.Linear(embedding_size, embedding_size)

        # Q6.3: Multi-head self-attention
        self.multi = multi
        if multi:
            self.heads = heads
            self.final_lin = nn.Linear(embedding_size, embedding_size)
        
        self.out = nn.Linear(embedding_size, num_cls)

    def forward(self, x):
        # Input tensor x; size (batch, time)
        x = x[:, :self.seq_length]  # trim to maximum length

        # Embedding vector; size (batch, time, emb)
        x = self.embedding(x) 
        batch_size, time, emb, device = x.shape[0], x.shape[1], x.shape[2], x.device
        
        if self.pos_emb:  # Q8: Add position embeddings to the input embeddings
            pos_embeddings = self.pos_embedding(torch.arange(time, device=device))
            x = x + pos_embeddings

        if self.layers:
            keys = self.k(x)
            queries = self.q(x)
            values = self.v(x)

            if self.multi:
                hemb = emb // self.heads  # embedding size per head

                # Reshape the keys, queries, and values
                keys = keys.reshape((batch_size, time, hemb, self.heads))
                queries = queries.reshape((batch_size, time, hemb, self.heads))
                values = values.reshape((batch_size, time, hemb, self.heads))

                # Reorder them to (batch_size, heads, time, hemb)
                keys = keys.movedim(source=3, destination=1)
                queries = queries.movedim(source=3, destination=1)
                values = values.movedim(source=3, destination=1)
            
            # Transpose the queries, swapping the 2 rightmost dims and 
            # compute the attention scores; size (batch, time, time)
            # if multi: size (batch, heads, time, time)
            weights = torch.matmul(keys, queries.transpose(-2, -1))

            # Q6.1: Scale the attention scores by dk; size (batch, time, time)
            # if multi: size (batch, heads, time, time)
            if self.scaled: weights = weights / (emb ** 0.5)

            # Softmax; size (batch, time, time) or (batch, heads, time, time) if multi
            weights = F.softmax(weights, dim=-1)
        
            # Weighted sum with the values: size (batch, time, emb)
            # (batch, heads, time, hemb) if multi
            x = torch.matmul(weights, values)

            if self.multi:
                x = x.movedim(source=1, destination=2)  # reorder to (batch, time, heads, hemb)
                x = x.reshape((batch_size, time, emb))  # concatenate individual head outputs
                x = self.final_lin(x)  # size (batch, time, emb)
        else:
            # Weights w': dot product; size (batch, time, time)
            weights = torch.bmm(x, x.transpose(1, 2))

            # Q6.1: Scale the dot product w'; size (batch, time, time)
            if self.scaled: weights = weights / (emb ** 0.5)
            
            # Softmax; size (batch, time, time)
            weights = F.softmax(weights, dim=2)
        
            # Weighted sum
            x = torch.bmm(weights, x)                

        if self.pool == 'mean':
            x = x.mean(dim=1)
        elif self.pool =='select':
            x = x[:,0,:]
        elif self.pool == 'max':
            x = x.max(dim=1)[0]          
        logits = self.out(x)

        return logits

class MultiHeadSelfAttention(nn.Module):
    def __init__(
            self,
            embedding_size=300,
            heads=6,
            causal=False,
    ):
        super().__init__()
        self.k = nn.Linear(embedding_size, embedding_size)
        self.q = nn.Linear(embedding_size, embedding_size)
        self.v = nn.Linear(embedding_size, embedding_size)
        self.final_lin = nn.Linear(embedding_size, embedding_size)
        self.heads = heads
        self.causal = causal  # Q11: mask out attention to future tokens

    def forward(self, x):
        batch_size, time, emb = x.shape[0], x.shape[1], x.shape[2]

        keys = self.k(x)
        queries = self.q(x)
        values = self.v(x)
        hemb = emb // self.heads  # embedding size per head

        # Reshape the keys, queries, and values
        keys = keys.reshape((batch_size, time, hemb, self.heads))
        queries = queries.reshape((batch_size, time, hemb, self.heads))
        values = values.reshape((batch_size, time, hemb, self.heads))

        # Reorder them to (batch_size, heads, time, hemb)
        keys = keys.movedim(source=3, destination=1)
        queries = queries.movedim(source=3, destination=1)
        values = values.movedim(source=3, destination=1)
        
        # Transpose the queries, swapping the 2 rightmost dims and 
        # compute the attention scores; size (batch, time, time)
        # if multi: size (batch, heads, time, time)
        weights = torch.matmul(keys, queries.transpose(-2, -1))

        # Q6.1: Scale the attention scores by dk; size (batch, time, time)
        # if multi: size (batch, heads, time, time)
        weights = weights / (emb ** 0.5)

        # Q11: causal mask. Row i of the weights gives the output at position i, and the column j
        # is the value it attends to (the softmax is over the last dim). Position i may only
        # look at j <= i, so we set everything above the diagonal (j > i) to -inf before the softmax.
        if self.causal:
            rows, cols = torch.triu_indices(time, time, offset=1, device=x.device)
            weights[..., rows, cols] = float('-inf')

        # Softmax; size (batch, time, time) or (batch, heads, time, time) if multi
        weights = F.softmax(weights, dim=-1)

        # Weighted sum with the values: size (batch, time, emb)
        # (batch, heads, time, hemb) if multi
        x = torch.matmul(weights, values)

        x = x.movedim(source=1, destination=2)  # reorder to (batch, time, heads, hemb)
        x = x.reshape((batch_size, time, emb))  # concatenate individual head outputs
        x = self.final_lin(x)  # size (batch, time, emb)

        return x

class Block(nn.Module):
    def __init__(
            self,
            embedding_size,
            heads,
            p_dropout=0.1,
            causal=False,
    ):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(embedding_size)
        self.attention = MultiHeadSelfAttention(embedding_size, heads, causal)
        self.dropout = nn.Dropout(p=p_dropout)
        self.layernorm2 = nn.LayerNorm(embedding_size)
        self.linear1 = nn.Linear(embedding_size, 4 * embedding_size)
        self.linear2 = nn.Linear(4 * embedding_size, embedding_size)
    
    def forward(self, x):
        y = self.layernorm1(x)
        y = self.attention(y)
        y = self.dropout(y)
        x = x + y  # residual connection

        y = self.layernorm2(x)

        # feed-forward block
        y = self.linear1(y)
        y = F.relu(y)
        y = self.linear2(y)

        y = self.dropout(y)
        return x + y  # residual connection

class Transformer(nn.Module):
    def __init__(
            self, 
            vocabulary_size, 
            num_cls, 
            embedding_size=300,
            heads=6,
            seq_length=256,
            p_dropout=0.1,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.embedding = nn.Embedding(vocabulary_size, embedding_size)
        self.pos_embedding = nn.Embedding(seq_length, embedding_size)
        self.block1 = Block(embedding_size, heads, p_dropout)
        self.block2 = Block(embedding_size, heads, p_dropout)
        self.block3 = Block(embedding_size, heads, p_dropout)
        self.out = nn.Linear(embedding_size, num_cls)

    def forward(self, x):
        # Input tensor x; size (batch, time)
        x = x[:, :self.seq_length]  # trim to maximum length

        # Embedding vector; size (batch, time, emb)
        x = self.embedding(x) 
        time, device = x.shape[1], x.device
        
        # Q8: Add position embeddings to the input embeddings
        pos_embeddings = self.pos_embedding(torch.arange(time, device=device))
        x = x + pos_embeddings

        # Transformer blocks
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)     

        x = x[:,0,:]  # select pool      
        logits = self.out(x)
        return logits


def padding(lists, pad_index):
    # maximum length of data
    max_len = max(len(seq) for seq in lists)

    padded_lists = []
    for seq in lists:
        while len(seq) < max_len:
            seq = seq + [pad_index]
        padded_lists.append(seq)

    batch = torch.tensor(padded_lists, dtype=torch.long)

    return batch

def create_batches(x, y, batch_size, pad_index):
    batches = []
    indices = list(range(len(x)))
    random.shuffle(indices)

    for i in range(0,len(indices),batch_size):
        batch_indices = indices[i:i+batch_size]
        x_batch = padding([x[j] for j in batch_indices], pad_index)
        y_batch = torch.tensor([y[j] for j in batch_indices], dtype=torch.long)
        batches.append((x_batch, y_batch))
    
    return batches
    
def train(model, x_train, y_train, x_val, y_val, pad_index, epochs, learning_rate, batch_size):
    optimizer = torch.optim.Adam(model.parameters(), learning_rate)
    history = []

    for epoch in range(1, epochs + 1):
        # training
        model.train()
        total_loss = 0.0

        batches = create_batches(x_train, y_train, batch_size, pad_index)
        for x_batch, y_batch in batches:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(batches)

        # validation
        model.eval()
        correct = 0

        with torch.no_grad():
            for x_batch, y_batch in create_batches(x_val, y_val, batch_size, pad_index):
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                predictions = model(x_batch).argmax(dim=1)
                correct += (predictions == y_batch).sum().item()

        val_accuracy = correct / len(x_val)
        history.append(val_accuracy)
        #print("epoch: ", epoch, ", train loss: ", train_loss, ", validation accuracy: ", val_accuracy)

    return history

def objectiveSynth(trial, question=5, epochs=30):
    """Synth data with select pooling, using optuna to optimize hyperparameters"""
    # hyperparameters to tune
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [8, 16, 32, 64])

    if question == 7:
        scaled, layers, multi = True, True, True
    else:
        scaled, layers, multi = False, False, False

    model = SelfAttention(len(i2w_synth), numcls_synth, 
                          embedding_size=300, pool='select',
                          scaled=scaled, layers=layers, 
                          multi=multi).to(device)

    history = train(model, x_train_synth, y_train_synth, x_val_synth, y_val_synth, w2i_synth['.pad'], 
                    epochs=epochs, learning_rate=lr, batch_size=batch_size)
    print("trial: ", trial.number, ", lr: ", lr, ", batch size: ", batch_size, ", best val acc: ", max(history))
    return max(history)

def objectiveXor(trial, question=5, epochs=30):
    """XOR select pooling, using optuna to optimize hyperparameters"""
    seq_length = 2
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [8, 16, 32, 64])
    scaled, layers, multi, pos_emb = False, False, False, False
    if question == 7:
        scaled, layers, multi = True, True, True
    elif question == 8:
        pos_emb = True

    model = SelfAttention(len(i2w_xor), numcls_xor, embedding_size=300, 
                          pool='select', scaled=scaled, layers=layers, 
                          multi=multi, pos_emb=pos_emb, seq_length=seq_length).to(device)

    history = train(model, x_train_xor, y_train_xor, x_val_xor, y_val_xor, w2i_xor['.pad'], 
                    epochs=epochs, learning_rate=lr, batch_size=batch_size)
    print("trial: ", trial.number, ", lr: ", lr, ", batch size: ", batch_size, ", score: ", max(history))
    return max(history)

def objectiveIMDB(trial, question=5, epochs=30):
    """IMDB max pooling, using optuna to optimize hyperparameters"""
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [8, 16, 32, 64])
    if question == 9:
        p_dropout = trial.suggest_float('p_dropout', 0.05, 0.2)
        model = Transformer(len(i2w_imdb), numcls_imdb,
                            embedding_size=300, heads=6,
                            seq_length=256, p_dropout=p_dropout).to(device)
    else:
        scaled, layers, multi = False, False, False
        if question == 7:
            scaled, layers, multi = True, True, True
        
        model = SelfAttention(len(i2w_imdb), numcls_imdb, embedding_size=300, pool='max',
                            scaled=scaled, layers=layers, multi=multi).to(device)

    history = train(model, x_train_imdb, y_train_imdb, x_val_imdb, y_val_imdb, w2i_imdb['.pad'], 
                    epochs=epochs, learning_rate=lr, batch_size=batch_size)
    print("trial: ", trial.number, ", lr: ", lr, ", batch size: ", batch_size, ", score: ", max(history))
    return max(history)

def synth_experiments(epochs_final=100, question=5, pool='select'):
    """Experiments with best hyperparameter configurations from the optuna search"""
    print(f'Synth experiments for question {question}')
    scaled, layers, multi = False, False, False
    if question == 3:
        configs = [  # (learning rate, batch size)
            (1e-3, 64)
        ]
    elif question == 5:
        configs = [  # (learning rate, batch size)
            (0.008614, 16),
            (0.007430, 8),
            (0.009969, 16),
            (0.003224, 16),
        ]
    else:
        scaled, layers, multi = True, True, True
        configs = [  # (learning rate, batch size)
            (0.0004351, 64)
        ]

    for learning_rate, batch_size in configs:
        print("lr: ", learning_rate, ", batch size: ", batch_size)

        if question == 3:
            model = NeuralNetwork(len(i2w_synth), numcls_synth, 
                                  embedding_size=300, pool=pool).to(device)
        else:
            model = SelfAttention(len(i2w_synth), numcls_synth, 
                                  embedding_size=300, pool=pool,
                                  scaled=scaled, layers=layers, 
                                  multi=multi).to(device)
        
        history = train(model, x_train_synth, y_train_synth, x_val_synth, y_val_synth, w2i_synth['.pad'], 
                        epochs_final, learning_rate, batch_size)
        
        best_acc = max(history)
        best_epoch = history.index(best_acc) + 1   # first epoch with the highest accuracy
        print("lr: ", learning_rate, ", batch size: ", batch_size, ", best epoch: ", best_epoch, ", best val acc: ", best_acc, ", final epoch val acc: ", history[-1])


def xor_experiments(epochs_final=100, question=5, pool='select'):
    print(f'XOR experiments for question {question}')
    scaled, layers, multi, pos_emb = False, False, False, False
    if question == 3:
        configs = [  # (learning rate, batch size)
            (1e-3, 64)
        ]
    elif question == 5:
        configs = [  # (learning rate, batch size)
            (0.007079, 8), 
            (0.002973, 64),   
            (0.001702, 16),    
            (0.005446, 32),   
            (0.006270, 32),   
            (0.001639, 8),   
            (0.007029, 64), 
            (0.002053, 32),    
            (0.003471, 64),  
            (0.006184, 16),  
        ]
    elif question == 8:
        pos_emb = True
        configs = [  # (learning rate, batch size)
            (4.312e-3, 8),
            (7.869e-3, 8),
            (9.028e-3, 8),
            (3.193e-3, 8),
        ]
    elif question == 7:
        scaled, layers, multi = True, True, True
        configs = [  # (learning rate, batch size)
            (0.0004979, 32)
        ]

    for learning_rate, batch_size in configs:
        print("lr: ", learning_rate, ", batch size: ", batch_size)

        if question == 3:
            model = NeuralNetwork(len(i2w_xor), numcls_xor, 
                                  embedding_size=300, pool=pool).to(device)
        else:
            model = SelfAttention(len(i2w_xor), numcls_xor, 
                                  embedding_size=300, pool=pool,
                                  scaled=scaled, layers=layers, 
                                  multi=multi, pos_emb=pos_emb).to(device)
        
        history = train(model, x_train_xor, y_train_xor, x_val_xor, y_val_xor, w2i_xor['.pad'], 
                        epochs_final, learning_rate, batch_size)
        
        best_acc = max(history)
        best_epoch = history.index(best_acc) + 1   # first epoch with the highest accuracy
        print("lr: ", learning_rate, ", batch size: ", batch_size, 
              ", best epoch: ", best_epoch, ", best val acc: ", 
              best_acc, ", final epoch val acc: ", history[-1])
    
def imdb_experiments(epochs_final=30, question=5, pool='max'):
    print(f'IMDB experiments for question {question}')
    scaled, layers, multi = False, False, False
    configs = [(1e-3, 64, 0.1)]  # learning_rate, batch_size, p_dropout
    if question == 3:
        model = NeuralNetwork(len(i2w_imdb), numcls_imdb, 
                              embedding_size=300, pool=pool).to(device)
    elif question == 9:
        configs = [  # learning_rate, batch_size, p_dropout
            (5.143e-4, 32, 0.1068),
            (1.178e-3, 32, 0.1373),
            (1.195e-3, 64, 0.1500),
            (5.970e-4, 64, 0.1627),
            (3.878e-4, 16, 0.1859),
            (2.205e-3, 64, 0.1841),
        ]
    else:
        if question == 7:
            scaled, layers, multi = True, True, True

        model = SelfAttention(len(i2w_imdb), numcls_imdb, 
                              embedding_size=300, pool=pool,
                              scaled=scaled, layers=layers, 
                              multi=multi).to(device)
    for learning_rate, batch_size, p_dropout in configs:
        print("lr:", learning_rate, ", batch size:", 
              batch_size, ", p_dropout:", p_dropout)
        if question == 9:
            model = Transformer(len(i2w_imdb), numcls_imdb,
                                embedding_size=300, heads=6,
                                seq_length=256, p_dropout=p_dropout).to(device)
            
        history = train(model, x_train_imdb, y_train_imdb, x_val_imdb, y_val_imdb, w2i_imdb['.pad'], 
                        epochs_final, learning_rate, batch_size)
        
        best_acc = max(history)
        best_epoch = history.index(best_acc) + 1   # first epoch with the highest accuracy
        print("best epoch:", best_epoch, ", best val acc:", 
              best_acc, ", final epoch val acc:", history[-1], "\n")

def optuna_search(question=5, epochs=30, data='synth', n_trials=20, timeout=3600):
    print(f'Optuna search for question {question} and data {data}')
    study = optuna.create_study(direction='maximize')
    if data == 'synth':
        study.optimize(lambda trial: objectiveSynth(trial, question=question, epochs=epochs), n_trials=n_trials, timeout=timeout)
    elif data == 'xor':
        study.optimize(lambda trial: objectiveXor(trial, question=question, epochs=epochs), n_trials=n_trials, timeout=timeout)
    elif data == 'imdb':
        study.optimize(lambda trial: objectiveIMDB(trial, question=question, epochs=epochs), n_trials=n_trials, timeout=timeout)
    print("best val acc:", study.best_value)
    print("best params:", study.best_params)


if __name__ == '__main__':
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
    print(
        '\nAccelerator available:', torch.accelerator.is_available(),
        '\nDevice:', device, '\n'
    )

    # Load all data
    #(x_train_imdb, y_train_imdb), (x_val_imdb, y_val_imdb), (i2w_imdb, w2i_imdb), numcls_imdb = load_imdb(final=False)
    #(x_train_synth, y_train_synth), (x_val_synth, y_val_synth), (i2w_synth, w2i_synth), numcls_synth = load_imdb_synth()
    #(x_train_xor, y_train_xor), (x_val_xor, y_val_xor), (i2w_xor, w2i_xor), numcls_xor = load_xor()

    # Question 1-3: Neural Network experiments
    #imdb_experiments(epochs_final=30, question=3, pool='select')
    #xor_experiments(epochs_final=30, question=3, pool='select')
    #synth_experiments(epochs_final=30, question=3, pool='select')

    # Question 5: Simple self-attention experiments
    #optuna_search(question=5, epochs=30, data='synth', n_trials=20)
    #optuna_search(question=5, epochs=30, data='xor', n_trials=20)
    #imdb_experiments(epochs_final=30, question=5, pool='max')
    #synth_experiments(epochs_final=100, question=5)
    #xor_experiments(epochs_final=100, question=5)

    # Question 7: Full multi-head self-attention experiments
    #optuna_search(question=7, epochs=2, data='synth', n_trials=5)
    #optuna_search(question=7, epochs=2, data='xor', n_trials=5)
    #optuna_search(question=7, epochs=10, data='imdb', n_trials=10, timeout=2*3600)
    #imdb_experiments(epochs_final=5, question=7, pool='max')
    #synth_experiments(epochs_final=2, question=7)
    #xor_experiments(epochs_final=2, question=7)

    # Question 8: Simple self-attention with position embeddings
    #optuna_search(question=8, epochs=2, data='xor', n_trials=20)
    #xor_experiments(epochs_final=2, question=8)

    # Question 9: Transformer model with 3 blocks (layer normalization, 
    # feed-forward block [ReLU in between 2 linear layers], 
    # residual connections, and dropout), followed by a select pool
    #optuna_search(question=9, epochs=5, data='imdb', n_trials=15, timeout=3*3600)
    #imdb_experiments(epochs_final=30, question=9)

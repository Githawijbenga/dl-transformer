from data_trf import load_toy
from transformer import Block
import torch
from torch import nn
import torch.nn.functional as F
import math

# load the toy data: two strings of characters (1D tensors of character indices (dtype uint8))
(train, val), (i2c, c2i) = load_toy(final=False)


# question 10: slice out a batch of random instances from the data
def sample_batch(data, batch_size, length):
    """
    Slice batch_size random instances of the given length from a 1D tensor of token indices.
    data: 1D integer tensor with the full dataset
    :param batch_size: number of instances b
    :param length: length L of each instance
    :return: long tensor of size (b, L)
    """
    # no gradients needed, so this never becomes part of the computation graph
    with torch.no_grad():
        # random start indices between 0 and N - L (inclusive), so every slice fits in the data
        starts = torch.randint(0, data.size(0) - length + 1, (batch_size,))
        # (b, 1) + (1, L) -> (b, L) matrix of indices, slice everything in one operation
        indices = starts[:, None] + torch.arange(length)[None, :]
        batch = data[indices].long()

    return batch
 

def sample_input_target(data, batch_size, length):
    """
    Sample a batch of length L+1 and split it into the input and the target (the input shifted one to the left).
    returns input and target, both long tensors of size (b, L)
    """
    batch = sample_batch(data, batch_size, length + 1)
    return batch[:, :-1], batch[:, 1:]


# question 11: autoregressive transformer (GPT style)
class AutoregressiveTransformer(nn.Module):
    def __init__(
            self,
            vocabulary_size,
            embedding_size=300,
            heads=6,
            depth=6,
            context=256,
            p_dropout=0.1,
    ):
        super().__init__()
        self.context = context
        self.embedding = nn.Embedding(vocabulary_size, embedding_size)
        self.pos_embedding = nn.Embedding(context, embedding_size)
        # the transformer blocks from Q9, but with causal (masked) self-attention
        self.blocks = nn.Sequential(*[Block(embedding_size, heads, p_dropout, causal=True) for _ in range(depth)])
        # EXTRA (not asked in the assignment): the blocks apply layer norm before attention/feedforward,
        # so we normalise the final output once more (as in GPT-2)
        self.layernorm = nn.LayerNorm(embedding_size)
        self.out = nn.Linear(embedding_size, vocabulary_size)

    def forward(self, x):
        # Input tensor x; size (batch, time)
        # FOR Q13 (sampling): the seed grows longer than the context, so keep at most the last `context` tokens
        # (the position embeddings only go up to `context`)
        x = x[:, -self.context:]
        time = x.size(1)

        # token embeddings plus position embeddings; size (batch, time, emb)
        x = self.embedding(x) + self.pos_embedding(torch.arange(time, device=x.device))

        x = self.blocks(x)  # size (batch, time, emb)
        x = self.layernorm(x)  # EXTRA: final layer norm (see __init__)

        # no global pool: logits for the next token at every position; size (batch, time, vocab)
        return self.out(x)


# EXTRA: train on the GPU if there is one (cuda, or mps on a Mac)
def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def train_autoregressive(
        model,
        data,
        num_batches=1000,
        batch_size=64,
        length=256,
        learning_rate=3e-4,
        warmup=1000,
        clip=1.0,
        log_every=100,
        device=None,
):
    """
    Train the model to predict the next character. Every step samples a fresh random batch from the data.
    returns lists with the training loss (per token) and the gradient norm for every batch
    """
    device = device or get_device()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # FOR Q13 (tip): learning rate warmup: increase the learning rate linearly from 0 to learning_rate over `warmup` batches
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup))

    losses, grad_norms = [], []
    model.train()
    for step in range(1, num_batches + 1):
        inputs, targets = sample_input_target(data, batch_size, length)
        inputs, targets = inputs.to(device), targets.to(device)

        logits = model(inputs)  # size (batch, time, vocab)
        # cross_entropy expects the classes in dim 1: (batch, vocab, time) against targets of size (batch, time)
        # FOR Q14: loss per token: sum over all tokens and divide by the number of tokens
        # (gives the same value as the default reduction='mean')
        loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction='sum') / targets.numel()

        optimizer.zero_grad()
        loss.backward()
        # FOR Q13 (tip): gradient clipping; returns the total gradient norm before clipping,
        # which we store for the gradient norm plots of Q13
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        grad_norms.append(grad_norm.item())
        if step % log_every == 0:
            print("batch: ", step, ", loss: ", round(sum(losses[-log_every:]) / log_every, 4),
                  ", grad norm: ", round(grad_norms[-1], 4), ", lr: ", scheduler.get_last_lr()[0])

    return losses, grad_norms


# question 12: validation loss in bits, only at the last position
def validation_loss(model, data, num_batches=1000, batch_size=32, length=256, device=None):
    """
    Estimate how well the model predicts the next character when it has a full context.
    For every random slice we only score the prediction at the last position: -log2 p(t) of the target t.
    returns the average over num_batches * batch_size slices, in bits
    """
    device = device or get_device()
    model.to(device)
    was_training = model.training
    model.eval()  # turn off dropout

    total, count = 0.0, 0
    with torch.no_grad():
        for _ in range(num_batches):
            inputs, targets = sample_input_target(data, batch_size, length)
            inputs, targets = inputs.to(device), targets.to(device)

            logits = model(inputs)[:, -1, :]  # prediction at the last position; size (batch, vocab)
            # cross entropy = -ln p(t), summed over the batch (in nats)
            total += F.cross_entropy(logits, targets[:, -1], reduction='sum').item()
            count += batch_size

    model.train(was_training)
    # convert from nats (natural log) to bits (log base 2): log2(p) = ln(p) / ln(2)
    return total / count / math.log(2)


if __name__ == '__main__':
    # quick check of question 10
    inputs, targets = sample_input_target(train, batch_size=4, length=32)
    print("input size: ", inputs.size(), ", target size: ", targets.size(), ", dtype: ", inputs.dtype)

    for i in range(2):
        print("input : ", ''.join(i2c[c] for c in inputs[i].tolist()))
        print("target: ", ''.join(i2c[c] for c in targets[i].tolist()))

    # EXTRA: test run for question 11 to check that the loss goes down (2000 batches, ~20 min on mps)
    model = AutoregressiveTransformer(len(i2c), embedding_size=300, heads=6, depth=6, context=256, p_dropout=0.1)

    # question 12: validation loss at initialization (a uniform guess over the vocabulary would be log2(vocab) bits)
    print("uniform guess: ", math.log2(len(i2c)), " bits")
    print("validation loss at initialization: ", validation_loss(model, val), " bits")

    losses, grad_norms = train_autoregressive(model, train, num_batches=2000, batch_size=32, length=256,
                                              learning_rate=3e-4, warmup=500, clip=1.0, log_every=100)

    # question 12: validation loss after training
    print("validation loss after training: ", validation_loss(model, val), " bits")

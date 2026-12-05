# question 13: copy of autoregressive.py (Q10-12), extended with sampling, periodic validation and plots
from data_trf import load_toy
from transformer import Block
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributions as dist
import math
import argparse
import os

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
        # self.layernorm = nn.LayerNorm(embedding_size)
        self.out = nn.Linear(embedding_size, vocabulary_size)

    def forward(self, x):
        # Input tensor x; size (batch, time)
        # Q13 (sampling): the seed grows longer than the context, so keep at most the last `context` tokens
        # (the position embeddings only go up to `context`)
        x = x[:, -self.context:]
        time = x.size(1)

        # token embeddings plus position embeddings; size (batch, time, emb)
        x = self.embedding(x) + self.pos_embedding(torch.arange(time, device=x.device))

        x = self.blocks(x)  # size (batch, time, emb)
        # x = self.layernorm(x)  # EXTRA: final layer norm (see __init__)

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
        val_data=None,
        eval_every=None,
        val_batches=1000,
        sample_length=200,
):
    """
    Train the model to predict the next character. Every step samples a fresh random batch from the data.
    Q13: if val_data and eval_every are given, compute the validation loss and print a sample every eval_every
    batches (and once before training).
    returns lists with the training loss (per token) and the gradient norm for every batch, and a list of
    (batch, validation loss in bits, sample) tuples
    """
    device = device or get_device()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # Q13 (tip): learning rate warmup: increase the learning rate linearly from 0 to learning_rate over `warmup` batches
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup))

    losses, grad_norms, evals = [], [], []

    # Q13: validation loss and a sample from the model
    def evaluate(step):
        val_loss = validation_loss(model, val_data, num_batches=val_batches, batch_size=batch_size,
                                   length=length, device=device)
        text = sample_text(model, val_data, length=sample_length, device=device)
        evals.append((step, val_loss, text))
        print("batch: ", step, ", validation loss: ", round(val_loss, 4), " bits")
        print("sample: ", text)

    do_eval = val_data is not None and eval_every is not None
    if do_eval:
        evaluate(0)  # before training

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
        # Q13 (tip): gradient clipping; returns the total gradient norm before clipping,
        # which we store for the gradient norm plots
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        grad_norms.append(grad_norm.item())
        if step % log_every == 0:
            print("batch: ", step, ", loss: ", round(sum(losses[-log_every:]) / log_every, 4),
                  ", grad norm: ", round(grad_norms[-1], 4), ", lr: ", scheduler.get_last_lr()[0])
        if do_eval and step % eval_every == 0:
            evaluate(step)

    return losses, grad_norms, evals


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


# question 13: sampling from the model
def sample(lnprobs, temperature=1.0):
    """
    Sample an element from a categorical distribution (function given in the assignment)
    :param lnprobs: Outcome logits
    :param temperature: Sampling temperature. 1.0 follows the given distribution, 0.0 returns the maximum probability element.
    :return: The index of the sampled element.
    """
    if temperature == 0.0:
        return lnprobs.argmax()

    p = F.softmax(lnprobs / temperature, dim=0)
    cd = dist.Categorical(p)

    return cd.sample()


def generate(model, seed, length=200, temperature=1.0, device=None):
    """
    Pass the seed through the model, sample the next character from the prediction at the last position,
    add it to the seed and repeat.
    :param seed: 1D long tensor with the seed characters
    returns a 1D tensor with the seed followed by `length` sampled characters
    """
    device = device or get_device()
    was_training = model.training
    model.eval()  # turn off dropout

    sequence = seed.to(device)
    with torch.no_grad():
        for _ in range(length):
            # the model expects a batch, so add a batch dimension of 1; the forward crops to the last `context` tokens
            logits = model(sequence[None, :])[0, -1, :]  # logits for the next character; size (vocab)
            next_char = sample(logits, temperature)
            sequence = torch.cat([sequence, next_char[None]])

    model.train(was_training)
    return sequence


def sample_text(model, data, seed_length=16, length=200, temperature=1.0, device=None):
    """
    Slice a random seed of seed_length (S = 16) characters from the data and generate a continuation.
    returns the text as a string, with the seed between [ ] so you can see where the model takes over
    """
    seed = sample_batch(data, 1, seed_length)[0]
    sequence = generate(model, seed, length, temperature, device).tolist()
    return '[' + ''.join(i2c[c] for c in sequence[:seed_length]) + ']' + ''.join(i2c[c] for c in sequence[seed_length:])


# question 13: plot the training loss, gradient norm and validation loss
def plot_curves(losses, grad_norms, evals, path, window=100):
    import matplotlib
    matplotlib.use('Agg')  # only save to a file, don't open a window
    import matplotlib.pyplot as plt

    def smooth(values):  # moving average over `window` batches, so the curves are readable
        return [sum(values[max(0, i - window + 1):i + 1]) / len(values[max(0, i - window + 1):i + 1])
                for i in range(len(values))]

    batches = range(1, len(losses) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(batches, losses, alpha=0.3, label='per batch')
    axes[0].plot(batches, smooth(losses), label='moving average (%d)' % window)
    axes[0].set(title='training loss', xlabel='batch', ylabel='loss per token (nats)')
    axes[0].legend()

    axes[1].plot(batches, grad_norms, alpha=0.3, label='per batch')
    axes[1].plot(batches, smooth(grad_norms), label='moving average (%d)' % window)
    axes[1].set(title='gradient norm (before clipping)', xlabel='batch', ylabel='norm')
    axes[1].legend()

    axes[2].plot([e[0] for e in evals], [e[1] for e in evals], marker='o')
    axes[2].set(title='validation loss (last position)', xlabel='batch', ylabel='bits per character')

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batches', type=int, default=50_000)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--warmup', type=int, default=1000)
    parser.add_argument('--eval-every', type=int, default=10_000)
    parser.add_argument('--val-batches', type=int, default=1000)  # 1000 batches of 32 = 32 000 validation samples
    parser.add_argument('--out', default='results')
    args = parser.parse_args()

    # question 13: train for 50 000 batches, validation loss and a sample every 10 000 batches
    model = AutoregressiveTransformer(len(i2c), embedding_size=300, heads=6, depth=6, context=256, p_dropout=0.1)
    print("batches: ", args.batches, ", batch size: ", args.batch_size, ", lr: ", args.lr, ", warmup: ", args.warmup)

    losses, grad_norms, evals = train_autoregressive(
        model, train, num_batches=args.batches, batch_size=args.batch_size, length=256,
        learning_rate=args.lr, warmup=args.warmup, clip=1.0, log_every=100,
        val_data=val, eval_every=args.eval_every, val_batches=args.val_batches)

    os.makedirs(args.out, exist_ok=True)
    plot_curves(losses, grad_norms, evals, os.path.join(args.out, 'q13_curves.png'))
    with open(os.path.join(args.out, 'q13_samples.txt'), 'w') as f:
        for step, val_loss, text in evals:
            f.write("batch %d, validation loss %.4f bits\n%s\n\n" % (step, val_loss, text))
    # EXTRA: save the trained model, so we can continue from it or sample more later (Q14)
    torch.save(model.state_dict(), os.path.join(args.out, 'q13_model.pt'))
    print("saved q13_curves.png, q13_samples.txt and q13_model.pt in", args.out)

from data_trf import load_toy
from transformer import Block
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributions as dist  # Q13: added (sampling)
import math
import argparse  # Q13: added
import copy  # Q14: added (copy of the best model)
import os  # Q13: added

# load the toy data: two strings of characters (1D tensors of character indices (dtype uint8))
# (train, val), (i2c, c2i) = load_toy(final=False)  # Q10-13 (100 000 training characters); Q14: loaded in __main__ with a larger ntrain


# question 10: slice out a batch of random instances from the data
def sample_batch(data, batch_size, length):
    """ Slice batch_size random instances of the given length from character strings """
    # no gradients needed
    with torch.no_grad():
        # random start indices between 0 and N - L (inclusive)
        starts = torch.randint(0, data.size(0) - length + 1, (batch_size,))
        # (b, 1) + (1, L) -> (b, L)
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
            final_norm=False,  # Q14
    ):
        super().__init__()
        self.context = context
        self.embedding = nn.Embedding(vocabulary_size, embedding_size)
        self.pos_embedding = nn.Embedding(context, embedding_size)
        # transformer blocks from Q9, but with causal (masked) self-attention
        self.blocks = nn.Sequential(*[Block(embedding_size, heads, p_dropout, causal=True) for _ in range(depth)])
        # Q14: optional final layer norm before the output layer (as in GPT-2)
        self.layernorm = nn.LayerNorm(embedding_size) if final_norm else nn.Identity()
        self.out = nn.Linear(embedding_size, vocabulary_size)

    def forward(self, x):
        # Input tensor x; size (batch, time)
        # Q13 added (sampling): keep max the last `context` tokens
        x = x[:, -self.context:]
        time = x.size(1)

        # token embeddings plus position embeddings; size (batch, time, emb)
        x = self.embedding(x) + self.pos_embedding(torch.arange(time, device=x.device))

        x = self.blocks(x)  # size (batch, time, emb)
        x = self.layernorm(x)  # Q14: added (does nothing unless final_norm=True)

        # no global pool: logits for the next token at every position; size (batch, time, vocab)
        return self.out(x)


# train on the GPU if there is one (cuda, or mps on a Mac)
def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# def train_autoregressive(model, data, num_batches=1000, batch_size=64, length=256, learning_rate=3e-4,
#                          warmup=1000, clip=1.0, log_every=100, device=None):  # Q11-12
# def train_autoregressive(model, data, num_batches=1000, batch_size=64, length=256, learning_rate=3e-4,
#                          warmup=1000, clip=1.0, log_every=100, device=None,
#                          val_data=None, eval_every=None, val_batches=1000, sample_length=200):  # Q13
def train_autoregressive(model, train_data, val_data, i2c, num_batches=20_000, batch_size=32, length=256,
                         learning_rate=3e-4, warmup=1000, clip=1.0, log_every=100, eval_every=1000,
                         val_batches=313, lr_schedule='cosine', device=None):  # Q14
    """
    Train the model to predict the next character. Every step samples a fresh random batch from the data.
    Q13: compute the validation loss and a sample every eval_every batches (and once before training).
    Q14: keep the model with the lowest validation loss and load it at the end.
    returns the training loss (per token) and the gradient norm for every batch, the evaluations,
    and the batch and validation loss of the best model
    """
    device = device or get_device()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # learning rate warmup: increase the learning rate linearly from 0 to learning_rate over `warmup` batches
    # scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup))  # Q11-13

    # Q14: after the warmup either keep the learning rate fixed ('constant', as in Q11-13)
    # or decrease it smoothly to 0 at the last batch ('cosine')
    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        if lr_schedule == 'constant':
            return 1.0
        progress = (step - warmup) / max(1, num_batches - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)  # Q14

    # losses, grad_norms = [], []  # Q11-12
    losses, grad_norms, evals = [], [], []  # Q13: added evals
    best_loss, best_state, best_step = float('inf'), None, 0  # Q14: added

    # Q13: validation loss and a sample from the model
    def evaluate(step):
        nonlocal best_loss, best_state, best_step  # Q14: added
        # val_loss = validation_loss(model, val_data, num_batches=val_batches, batch_size=batch_size,
        #                            length=length, device=device)  # Q13
        val_loss = validation_loss(model, val_data, val_batches, batch_size, length, device)  # Q14 (same call)
        # text = sample_text(model, val_data, length=sample_length, device=device)  # Q13
        seed, text = sample_text(model, val_data, i2c, device=device)  # Q14: returns seed and text separately
        # evals.append((step, val_loss, text))  # Q13
        evals.append((step, val_loss, seed, text))  # Q14
        if val_loss < best_loss:  # Q14: added: keep a copy of the best model so far
            best_loss, best_step = val_loss, step
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        # print("batch: ", step, ", validation loss: ", round(val_loss, 4), " bits")  # Q13
        print("batch: ", step, ", validation loss: ", round(val_loss, 4), " bits, best: ", round(best_loss, 4),
              " at batch ", best_step, flush=True)  # Q14
        # print("sample: ", text)  # Q13
        print("sample: [" + seed + "]" + text, flush=True)  # Q14

    # do_eval = val_data is not None and eval_every is not None  # Q13 
    # if do_eval:  # Q13
    evaluate(0)  # Q13: added: before training

    model.train()
    for step in range(1, num_batches + 1):
        # inputs, targets = sample_input_target(data, batch_size, length)  # Q11-13
        inputs, targets = sample_input_target(train_data, batch_size, length)  # Q14: renamed data -> train_data
        inputs, targets = inputs.to(device), targets.to(device)

        logits = model(inputs)  # size (batch, time, vocab)
        # cross_entropy expects the classes in dim 1: (batch, vocab, time) against targets of size (batch, time)
        # loss per token: sum over all tokens and divide by the nr of tokens
        loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction='sum') / targets.numel()

        optimizer.zero_grad()
        loss.backward()
        # gradient clipping; returns the total gradient norm before clipping, which we store for the plots
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        grad_norms.append(grad_norm.item())
        if step % log_every == 0:
            print("batch: ", step, ", loss: ", round(sum(losses[-log_every:]) / log_every, 4),
                  ", grad norm: ", round(grad_norms[-1], 4), ", lr: ", scheduler.get_last_lr()[0], flush=True)
        # if do_eval and step % eval_every == 0:  # Q13
        if step % eval_every == 0:  # Q14 (evaluation always on)
            evaluate(step)

    model.load_state_dict(best_state)  # Q14: added: continue with the best model
    # return losses, grad_norms  # Q11-12
    # return losses, grad_norms, evals  # Q13
    return losses, grad_norms, evals, best_step, best_loss  # Q14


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
    Sample an element from a categorical distribution (function from assignment)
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


# def sample_text(model, data, seed_length=16, length=200, temperature=1.0, device=None):  # Q13
def sample_text(model, data, i2c, seed_length=16, length=200, temperature=1.0, device=None):  # Q14: i2c passed in
    """
    Slice a random seed of seed_length (S = 16) characters from the data and generate a continuation, return as string.
    """
    seed = sample_batch(data, 1, seed_length)[0]
    sequence = generate(model, seed, length, temperature, device).tolist()
    # return '[' + ''.join(i2c[c] for c in sequence[:seed_length]) + ']' + ''.join(i2c[c] for c in sequence[seed_length:])  # Q13
    return ''.join(i2c[c] for c in sequence[:seed_length]), ''.join(i2c[c] for c in sequence[seed_length:])  # Q14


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
    # Q10: check the batch slicing (uses the Q10-13 data loading at the top)
    # inputs, targets = sample_input_target(train, batch_size=4, length=32)
    # print("input size: ", inputs.size(), ", target size: ", targets.size(), ", dtype: ", inputs.dtype)
    # for i in range(2):
    #     print("input : ", ''.join(i2c[c] for c in inputs[i].tolist()))
    #     print("target: ", ''.join(i2c[c] for c in targets[i].tolist()))

    # Q11-12: train for 2000 batches (checks that the loss goes down), validation loss before and after
    # (uses the Q11-12 version of train_autoregressive)
    # model = AutoregressiveTransformer(len(i2c), embedding_size=300, heads=6, depth=6, context=256, p_dropout=0.1)
    # print("uniform guess: ", math.log2(len(i2c)), " bits")
    # print("validation loss at initialization: ", validation_loss(model, val), " bits")
    # losses, grad_norms = train_autoregressive(model, train, num_batches=2000, batch_size=32, length=256,
    #                                           learning_rate=3e-4, warmup=500, clip=1.0, log_every=100)
    # print("validation loss after training: ", validation_loss(model, val), " bits")

    # Q13: train for 50 000 batches, validation loss and a sample every 10 000 batches
    # (uses the Q13 versions of train_autoregressive and sample_text)
    # parser = argparse.ArgumentParser()
    # parser.add_argument('--batches', type=int, default=50_000)
    # parser.add_argument('--batch-size', type=int, default=32)
    # parser.add_argument('--lr', type=float, default=3e-4)
    # parser.add_argument('--warmup', type=int, default=1000)
    # parser.add_argument('--eval-every', type=int, default=10_000)
    # parser.add_argument('--val-batches', type=int, default=1000)  # 1000 batches of 32 = 32 000 validation samples
    # parser.add_argument('--out', default='results')
    # args = parser.parse_args()
    #
    # model = AutoregressiveTransformer(len(i2c), embedding_size=300, heads=6, depth=6, context=256, p_dropout=0.1)
    # losses, grad_norms, evals = train_autoregressive(
    #     model, train, num_batches=args.batches, batch_size=args.batch_size, length=256,
    #     learning_rate=args.lr, warmup=args.warmup, clip=1.0, log_every=100,
    #     val_data=val, eval_every=args.eval_every, val_batches=args.val_batches)
    #
    # os.makedirs(args.out, exist_ok=True)
    # plot_curves(losses, grad_norms, evals, os.path.join(args.out, 'q13_curves.png'))
    # with open(os.path.join(args.out, 'q13_samples.txt'), 'w') as f:
    #     for step, val_loss, text in evals:
    #         f.write("batch %d, validation loss %.4f bits\n%s\n\n" % (step, val_loss, text))
    # torch.save(model.state_dict(), os.path.join(args.out, 'q13_model.pt'))

    # Q14: full training run on a much larger training set, keeping the best model
    parser = argparse.ArgumentParser()
    parser.add_argument('--ntrain', type=int, default=50_000_000)  # number of training characters (Q10-13: 100 000)
    parser.add_argument('--lr-schedule', choices=['cosine', 'constant'], default='cosine')
    parser.add_argument('--batches', type=int, default=20_000)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--warmup', type=int, default=1000)
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--val-batches', type=int, default=313)  # 313 batches of 32 = about 10 000 validation samples
    parser.add_argument('--final-norm', action='store_true')
    parser.add_argument('--num-samples', type=int, default=5)  # samples per temperature from the best model at the end
    parser.add_argument('--out', default='results/q14')
    args = parser.parse_args()
    print(vars(args), flush=True)

    # the validation set is the same as in Q10-13 (it is generated with its own seed)
    (train, val), (i2c, c2i) = load_toy(ntrain=args.ntrain, final=False)
    print("training characters: ", train.size(0), ", validation characters: ", val.size(0), flush=True)

    model = AutoregressiveTransformer(len(i2c), embedding_size=300, heads=6, depth=6, context=256, p_dropout=0.1,
                                      final_norm=args.final_norm)
    losses, grad_norms, evals, best_step, best_loss = train_autoregressive(
        model, train, val, i2c, num_batches=args.batches, batch_size=args.batch_size, learning_rate=args.lr,
        warmup=args.warmup, eval_every=args.eval_every, val_batches=args.val_batches, lr_schedule=args.lr_schedule)

    os.makedirs(args.out, exist_ok=True)
    plot_curves(losses, grad_norms, evals, os.path.join(args.out, 'curves.png'))
    torch.save(model.state_dict(), os.path.join(args.out, 'best_model.pt'))

    # final evaluation of the best model: more validation samples, and samples at two temperatures
    final_loss = validation_loss(model, val, num_batches=1000)
    with open(os.path.join(args.out, 'samples.txt'), 'w') as f:
        f.write("settings: %s\n" % vars(args))
        f.write("best model at batch %d, validation loss %.4f bits (32 000 samples)\n\n" % (best_step, final_loss))
        for temperature in [1.0, 0.5]:
            f.write("temperature %.1f:\n" % temperature)
            for _ in range(args.num_samples):
                seed, text = sample_text(model, val, i2c, temperature=temperature)
                f.write("[" + seed + "]" + text + "\n")
            f.write("\n")
        f.write("samples during training:\n")
        for step, val_loss, seed, text in evals:
            f.write("batch %d, validation loss %.4f bits\n[%s]%s\n" % (step, val_loss, seed, text))
    # final validation loss as a plain number, so run_q14.sh can compare runs
    with open(os.path.join(args.out, 'final_loss.txt'), 'w') as f:
        f.write("%.6f\n" % final_loss)
    print("best model at batch ", best_step, ", validation loss (32 000 samples): ", final_loss, " bits")
    print("saved curves.png, samples.txt, final_loss.txt and best_model.pt in", args.out)

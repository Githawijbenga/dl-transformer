from data_trf import load_toy
import torch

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


if __name__ == '__main__':
    # quick check of question 10
    input, target = sample_input_target(train, batch_size=4, length=32)
    print("input size: ", input.size(), ", target size: ", target.size(), ", dtype: ", input.dtype)

    for i in range(2):
        print("input : ", ''.join(i2c[c] for c in input[i].tolist()))
        print("target: ", ''.join(i2c[c] for c in target[i].tolist()))

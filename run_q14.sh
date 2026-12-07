#!/bin/bash
# question 14: three training runs one after the other (50M training characters, 20 000 batches each)
#   1. cosine learning rate decay, without final layer norm
#   2. cosine learning rate decay, with final layer norm
#   3. the better of 1 and 2 (lowest final validation loss), but with a constant learning rate (as in Q13)
set -e
cd "$(dirname "$0")"
PY=/opt/homebrew/Caskroom/miniconda/base/envs/dl-transformer/bin/python

$PY -u autoregressive_q14.py --lr-schedule cosine --out results/q14_cosine > results/q14_cosine.log 2>&1
$PY -u autoregressive_q14.py --lr-schedule cosine --final-norm --out results/q14_cosine_norm > results/q14_cosine_norm.log 2>&1

LOSS_PLAIN=$(cat results/q14_cosine/final_loss.txt)
LOSS_NORM=$(cat results/q14_cosine_norm/final_loss.txt)
echo "without final norm: $LOSS_PLAIN bits, with final norm: $LOSS_NORM bits"

if awk "BEGIN {exit !($LOSS_NORM < $LOSS_PLAIN)}"; then
    echo "winner: with final norm"
    $PY -u autoregressive_q14.py --lr-schedule constant --final-norm --out results/q14_constant_norm > results/q14_constant_norm.log 2>&1
else
    echo "winner: without final norm"
    $PY -u autoregressive_q14.py --lr-schedule constant --out results/q14_constant > results/q14_constant.log 2>&1
fi
echo "all Q14 runs done"

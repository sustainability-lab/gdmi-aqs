mode=train
model=ngp
exp_name=default
acquisition=max_dist
export CUDA_VISIBLE_DEVICES=3

# if model is cnp
if [ "$model" = "cnp" ]; then
    train_batch_size=16
    eval_batch_size=16
    num_epochs=200
    eval_freq=10
    lr=1e-3
fi

if [ "$model" = "banp" ]; then
    train_batch_size=16
    eval_batch_size=16
    num_epochs=200
    eval_freq=10
    lr=1e-3
fi

if [ "$model" = "canp" ]; then
    train_batch_size=16
    eval_batch_size=16
    num_epochs=200
    eval_freq=10
    lr=1e-3
fi

if [ "$model" = "anp" ]; then
    train_batch_size=16
    eval_batch_size=16
    num_epochs=200
    eval_freq=10
    lr=1e-3
fi

if [ "$model" = "tnpd" ]; then
    train_batch_size=16
    eval_batch_size=24
    num_epochs=300
    eval_freq=10
    lr=1e-3
fi
if [ "$model" = "tnpnd" ]; then
    train_batch_size=16
    eval_batch_size=16
    num_epochs=300
    eval_freq=10
    lr=1e-3
fi

if [ "$model" = "convgnp" ]; then
    train_batch_size=64
    eval_batch_size=16
    num_epochs=300
    eval_freq=10
    lr=1e-3
fi

if [ "$model" = "convcnp" ]; then
    train_batch_size=64
    eval_batch_size=16
    num_epochs=300
    eval_freq=10
    lr=1e-3
fi


if [ "$model" = "gp" ]; then
    train_batch_size=32
    eval_batch_size=16
    num_epochs=200
    eval_freq=1
    lr=1e-1
fi

if [ "$model" = "ngp" ]; then
    train_batch_size=32
    eval_batch_size=16
    num_epochs=200
    eval_freq=1
    lr=1e-1
fi

if [ "$model" = "tabpfn" ]; then
    train_batch_size=32
    eval_batch_size=16
    num_epochs=200
    eval_freq=1
    lr=1e-1
fi

if [ "$model" = "rf" ]; then
    train_batch_size=32
    eval_batch_size=16
    num_epochs=200
    eval_freq=1
    lr=1e-1
fi

if [ "$model" = "idw" ]; then
    train_batch_size=32
    eval_batch_size=16
    num_epochs=200
    eval_freq=1
    lr=1e-1
fi

python run.py --mode $mode --model $model --train_batch_size $train_batch_size --eval_batch_size $eval_batch_size --num_epochs $num_epochs --eval_freq $eval_freq --lr $lr --exp_name $exp_name --acquisition $acquisition
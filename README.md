<h1 style='text-align:center'>BP-TTA: Balanced and Prototype-Guided Test-Time Adaptation in Dynamic Scenarios</h1>

## Preparation

### Installation
Step by Step installation,
```bash
conda create -n bptta python=3.9.0
conda activate bptta

# install pip and dependencies for the fresh python
conda install -y ipython pip

# this installs required packages
pip install -r requirements.txt

# install robustbench
cd robustbench
pip install .
cd -
```

### Datasets

Download [CIFAR-10-C](https://zenodo.org/record/2535967#.ZDETTHZBxhF), [CIFAR-100-C](https://zenodo.org/record/3555552#.ZDES-XZBxhE) and [ImageNet-C](https://zenodo.org/record/2235448). (Running the code directly also works, since it automatically downloads the data set at the first running, but it's too slow to tolerate and has high requirements on internet stability)

Finally, the dataset directory should look as follows, 

```bash
BP-TTA
├── datasets
│   ├── CIFAR-10-C
│   ├── CIFAR-100-C
│   ├── ImageNet-C
...
```

## Code Running
Run BP-TTA by
```bash
python ptta.py -cfg configs/cifar10_c/bptta.yaml 

python ptta.py -cfg configs/cifar100_c/bptta.yaml 

python ptta.py -cfg configs/imagenet_c/bptta.yaml 
```

The hyper-parameters may be modified in `./configs/cifar10_c/bptta.yaml`, `./configs/cifar100_c/bptta.yaml`, and `configs/imagenet_c/bptta.yaml`.

## Acknowledgements
This project is based on the following open-source projects: [rotta](https://github.com/BIT-DA/RoTTA). We thank their authors for making the source code publicly available.
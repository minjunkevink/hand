conda create -y --prefix hands python=3.11
conda activate hands
# install torch
conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia 
conda install -c conda-forge ffmpeg
pip install -e .

git clone https://github.com/facebookresearch/r3m.git
cd r3m
pip install -e .
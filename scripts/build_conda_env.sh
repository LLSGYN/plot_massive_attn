# export http_proxy=http://10.8.5.5:3128
# export https_proxy=http://10.8.5.5:3128

conda remove -n plot_massive --all -y
conda create -n plot_massive python=3.10 pip -y

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate plot_massive

pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129
pip install transformers==4.56.0 datasets

pip install psutil ninja packaging
pip install flash-attn==2.8.3 --no-build-isolation

pip install seaborn rouge_score einops pandas fuzzywuzzy jieba rouge

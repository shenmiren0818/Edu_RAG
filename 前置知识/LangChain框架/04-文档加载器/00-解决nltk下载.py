
import urllib.request
import os

# 指定下载目录（选一个报错信息里出现的路径）
# target_dir = r"E:\nltk_data"
current_path = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_path)))
target_dir = os.path.join(project_dir, "nltk_data")

os.makedirs(target_dir, exist_ok=True)

# 下载地址（Gitee 镜像）
urls = {
    "tokenizers/punkt_tab.zip": "https://gitee.com/iceliooo/nltk_data/raw/gh-pages/packages/tokenizers/punkt_tab.zip",
    "taggers/averaged_perceptron_tagger_eng.zip": "https://gitee.com/iceliooo/nltk_data/raw/gh-pages/packages/taggers/averaged_perceptron_tagger_eng.zip"
}

for path, url in urls.items():
    full_path = os.path.join(target_dir, path)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    print(f"正在下载 {url} ...")
    urllib.request.urlretrieve(url, full_path)
    print(f"已保存到 {full_path}")

# 自动解压
from zipfile import ZipFile
for path in urls.keys():
    zip_path = os.path.join(target_dir, path)
    with ZipFile(zip_path, 'r') as zipObj:
        zipObj.extractall(os.path.dirname(zip_path))
    print(f"已解压 {zip_path}")

print("全部完成！现在可以运行你的主程序了。")
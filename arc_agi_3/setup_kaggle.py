import os
import json

kaggle_dir = os.path.expanduser("~/.kaggle")
os.makedirs(kaggle_dir, exist_ok=True)

token_path = os.path.join(kaggle_dir, "access_token")
token = "KGAT_dd8e242a2553b251982a4c491404193d"

with open(token_path, "w") as f:
    f.write(token)

os.chmod(token_path, 0o600)
print(f"Token do Kaggle gravado com sucesso em {token_path} e permissões definidas para 600!")


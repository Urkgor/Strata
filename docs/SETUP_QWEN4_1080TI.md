# Qwen4-35B-A3B sur GTX 1080 Ti (RHEL 8.6, CUDA 12.4) — tutoriel

Cible : RHEL 8.6, GTX 1080 Ti 11 Go (sm_61), 32 Go de RAM, CUDA 12.4.
Moteur : `strata-q4-lite` (dépôt `Urkgor/Strata`, branche `feature/q4-only`, sans ggml / llama.cpp).
Modèle : `strata-engine/Qwen4-35B-A3B-Strata`, pack **Compact** (11,5 Go).

> **Statut honnête** : le moteur compile pour sm_61 (vérifié, sans ggml). Aucun lancement n'a été fait sur une carte
> réelle : les étapes 5 et 6 sont la première exécution. Si quelque chose casse, copie-moi le message d'erreur.

## 0. Ce qu'il faut

| Élément | Taille | Où |
|---|---|---|
| `Qwen4-35B-A3B-Compact.strata` | 11,5 Go | modèle (experts répartis VRAM / RAM) |
| `Qwen4-35B-A3B-PLE-Q4.gguf` | 11,5 Go | table n-gram, **obligatoire**, lue sur disque/RAM, pas en VRAM |
| `Qwen4-35B-A3B-MTP.strata` | 0,4 Go | optionnel, décodage spéculatif |
| `tokenizer/` | 18 Mo | pour le serveur HTTP |

Disque libre : ~26 Go. Prends **Compact + PLE-Q4** : avec 32 Go de RAM, Balanced (22,6 Go) et Ultra (28,1 Go)
passeraient presque tous leurs experts par la RAM et le disque. Ne prends pas PLE-Q8_0 (21,8 Go).

## 1. Prérequis système

```sh
nvidia-smi                      # doit afficher "CUDA Version: 12.4" ou plus
sudo dnf install -y epel-release gcc-toolset-12 git cmake ninja-build zstd libzstd-devel
sudo dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo
sudo dnf install -y cuda-toolkit-12-4          # le toolkit seulement : le pilote est déjà là
/usr/local/cuda-12.4/bin/nvcc --version
```

- `gcc-toolset-12` est nécessaire : le gcc 8 de RHEL 8 est trop vieux pour C++20.
- `cmake` doit être ≥ 3.24 (`cmake --version` ; le paquet de RHEL 8 est souvent plus ancien → `pip install cmake` ou le binaire de cmake.org).
- Le serveur HTTP (étape 6) demande **Python ≥ 3.10**. RHEL 8.6 n'a que 3.9 : installe 3.12 avec `uv`
  (`curl -LsSf https://astral.sh/uv/install.sh | sh`, puis `uv venv --python 3.12 .venv`) ou passe en RHEL 8.8+.

## 2. Récupérer le code

```sh
git clone https://github.com/Urkgor/Strata.git
cd Strata
git checkout feature/q4-only
```

## 3. Compiler (sm_61)

```sh
source /opt/rh/gcc-toolset-12/enable
export PATH=/usr/local/cuda-12.4/bin:$PATH
cmake -S engine/src/q4lite -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DQ4LITE_CUDA_ARCH=61 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc
cmake --build build-q4lite -j4          # une dizaine de minutes sur 4 cœurs
build-q4lite/strata-q4-lite --version   # -> strata-q4-lite 0.1.77
python3 tools/check_no_ggml.py build-q4lite/strata-q4-lite     # optionnel : "no ggml / llama.cpp symbol"
```

## 4. Télécharger le modèle

```sh
pip install -U huggingface_hub
mkdir -p ~/models/qwen4 && cd ~/models/qwen4
hf download strata-engine/Qwen4-35B-A3B-Strata \
   --include "Qwen4-35B-A3B-Compact.strata" "Qwen4-35B-A3B-PLE-Q4.gguf" "Qwen4-35B-A3B-MTP.strata" \
             "tokenizer/*" "SHA256SUMS.txt" --local-dir .
sha256sum -c --ignore-missing SHA256SUMS.txt        # chaque fichier présent doit afficher OK
```

Le fichier `MTP.strata` a été mis à jour pour la nouvelle couche de brouillon de Qwen (2026-12-07) : si le tien date d'avant,
retélécharge-le (un `FAILED` au `sha256sum` le signale).

## 5. Premier test (sans serveur)

```sh
cd ~/Strata
M=~/models/qwen4
build-q4lite/strata-q4-lite --model $M/Qwen4-35B-A3B-Compact.strata --ple-gguf $M/Qwen4-35B-A3B-PLE-Q4.gguf --info
build-q4lite/strata-q4-lite --model $M/Qwen4-35B-A3B-Compact.strata --ple-gguf $M/Qwen4-35B-A3B-PLE-Q4.gguf \
      --device 0 --ids 1,2,3 --gen 16 --profile
```

Le moteur n'a pas de tokenizer : `--ids` prend des numéros de tokens. Ce test sert à vérifier le chargement, la
répartition VRAM / RAM (imprimée au démarrage) et les tokens/s (`--profile`). Les ids sortis ne sont pas lisibles.

## 6. Chat : le serveur HTTP (API OpenAI)

```sh
cd ~/Strata
uv venv --python 3.12 .venv && source .venv/bin/activate        # ou ton Python ≥ 3.10
uv pip install -r terminal/requirements.txt                     # (ou : pip install -r ...)
cat > ~/qwen4.json <<'EOF'
{
  "exe": "/CHEMIN/COMPLET/Strata/build-q4lite/strata-q4-lite",
  "args": ["--model", "/CHEMIN/COMPLET/models/qwen4/Qwen4-35B-A3B-Compact.strata",
           "--ple-gguf", "/CHEMIN/COMPLET/models/qwen4/Qwen4-35B-A3B-PLE-Q4.gguf",
           "--mtp", "/CHEMIN/COMPLET/models/qwen4/Qwen4-35B-A3B-MTP.strata", "--spec", "2",
           "--max-ctx", "16384", "--device", "0"],
  "tokenizer": "/CHEMIN/COMPLET/models/qwen4/tokenizer",
  "model_name": "qwen4-35b-a3b"
}
EOF
cd terminal
python -m serve.server --engine strata --config ~/qwen4.json --port 8080
```

Remplace `/CHEMIN/COMPLET` par tes vrais chemins (absolus). Quand le serveur affiche qu'il est prêt :

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Bonjour, présente-toi en une phrase."}],
  "temperature":1.0,"top_p":0.95,"top_k":20}'
```

N'importe quel client OpenAI-compatible peut pointer sur `http://127.0.0.1:8080/v1`.
Réglages recommandés par le modèle : avec réflexion `temperature 1.0, top_p 0.95, top_k 20` ; sans réflexion
`temperature 0.7, top_p 0.80, top_k 20, presence_penalty 1.5`.

## 7. Réglages pour 11 Go de VRAM / 32 Go de RAM

| Besoin | Option du moteur (dans `args`) |
|---|---|
| Moins de VRAM pour les experts (OOM au démarrage) | `--vram-budget 7` (Go) ou `--vram-reserve 1200` (Mo, 640 par défaut ; 1000 avec `--mtp`) |
| Contexte plus long | `--max-ctx 32768` (le cache KV grossit : 0,32 Go pour 32K en fp16) |
| Cache KV plus petit | `--kv int8` (ou `fp8`, `q4_0`) |
| Sans décodage spéculatif | retire `--mtp` et `--spec` (le MTP coûte ~1 Go de VRAM) |
| Réflexion « boucle » (plus lent d'un tiers) | `--loop 2 --loop-file Qwen4-35B-A3B-Loop.safetensors` |

Sans option, le moteur prend ce qui reste de VRAM après la réserve ; le reste des experts est lu depuis la RAM.
Surveille `nvidia-smi` et `free -g` pendant le chargement.

## 8. Si ça ne marche pas

| Symptôme | Piste |
|---|---|
| `nvcc fatal : Unsupported gpu architecture` / `gcc too old` | `source /opt/rh/gcc-toolset-12/enable` oublié, ou mauvais `nvcc` dans le `PATH` |
| `cmake ... CUDA compiler identification failed` | passe `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc` |
| `CUDA out of memory` au démarrage | `--vram-budget 6`, retire `--mtp`, baisse `--max-ctx` |
| Très lent / swap | RAM insuffisante : ferme les autres programmes, garde PLE-Q4 (pas Q8_0) |
| `ERR` au démarrage du serveur | lance d'abord l'étape 5 à la main, le message du moteur y est complet (stderr) |
| Texte incohérent | dis-le-moi avec la ligne de commande exacte : les noyaux Pascal n'ont jamais tourné sur ta carte |

## 9. Variante GGUF (ISTA GSQ-RCO, Unsloth) — avancé

Autre moteur : `strata` (pas `strata-q4-lite`), compilé avec `-DSTRATA_GEOMETRY=q4_lite`. Les noyaux GPU des experts
IQ1_S / IQ2_* des fichiers ISTA sont dans `main` (0.2.29). La recette complète (vue « tronc » du GGUF, pack des experts
`iq_pack.py`, profil d'experts, drafter MTP du fichier) est `docs/QWEN4_35B.md` sections 2, 3 et 14. Cette branche y ajoute
`--mtp-gguf auto` (drafter fabriqué depuis le fichier, sans Python) et la lecture des tenseurs fusionnés sans
`qwen4_split_gguf.py` : voir `docs/QWEN4_35B_A3B.md`. Rien de cela n'a tourné sur une 1080 Ti. Le chemin `.strata` ci-dessus
est plus court.

## 10. Alternative sans compiler

`docs/OLDER_GPUS.md` : `main` livre un moteur « CUDA 12 » prêt à l'emploi pour les GTX 10 (installeur de l'application ou
Terminal, `docs/INSTALL.md`). C'est la voie officielle ; ce tutoriel est la voie « depuis les sources, sans ggml » de cette branche.

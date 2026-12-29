# Nouvelle Architecture - Version 0.0.3

## Mise à jour de l'architecture pour les modèles installés avant la version 0.0.3

Si vous avez des modèles installés avec une version antérieure à la 0.0.3, voici les étapes pour adapter votre installation à la nouvelle architecture.

---

## Nouvelle Organisation de l'Arborescence

La nouvelle structure de répertoires se présente comme suit :

```
~/RKLLAMA
    └── models
        |
        |── DeepSeek-v3-7b
        |   |── Modelfile
        |   └── deepseek.rkllm
        |
        └── Llama3-7b
            |── Modelfile
            └── deepseek.rkllm
```

### Ancienne Architecture (Version 0.0.1)

Avant la mise à jour, l'organisation était la suivante :

```
~/RKLLAMA
    └── models
        |── llama3-7b.rkllm
        └── qwen2.5-3b.rkllm
```

---

## Déplacer les fichiers des modèles

rkllama ne déplace pas les fichiers des modèles. Créez un dossier pour chaque modèle et déplacez-y son fichier `.rkllm`. Le nom du dossier est le nom du modèle. Par exemple :

```bash
cd ~/RKLLAMA/models
mkdir llama3-7b
mv llama3-7b.rkllm llama3-7b/
```

Si des fichiers de modèle sont encore directement dans `models`, le serveur écrit à son démarrage un avertissement avec leurs noms dans son journal.

---

## Gestion des Erreurs

Si vous rencontrez l'erreur suivante lors du lancement d'un modèle :

```
- Modelfile not found in 'model_name' directory.
```

Créez le fichier `Modelfile` dans le dossier du modèle (voir « Exemple »). `FROM` est le nom du fichier `.rkllm` et `HUGGINGFACE_PATH` est un dépôt HuggingFace. Lancez ensuite le modèle à nouveau :

```bash
rkllama_client run model_name
```

### Remarques :
- **HUGGINGFACE_PATH** : Le dépôt HuggingFace est obligatoire même quand le dossier du modèle contient un dossier `tokenizer/`. Lors du `pull` d'un fichier `.rkllm`, ou sinon à la première requête de chat, de génération ou d'embedding, le tokenizer et le chattemplate y sont téléchargés une seule fois et enregistrés dans `tokenizer/` à l'intérieur du dossier du modèle. Quand ce dossier existe, il est utilisé à la place du téléchargement et aucune connexion internet n'est nécessaire (voir le README). Vous pouvez utiliser un dépôt différent de celui du modèle, à condition que le tokenizer corresponde et que le chattemplate convienne à vos besoins.
- Pour la version quantisée du modèle `Qwen2.5-3B`, vous pouvez utiliser le dépôt officiel comme **HUGGINGFACE_PATH** (exemple : [https://huggingface.co/Qwen/Qwen2.5-3B](https://huggingface.co/Qwen/Qwen2.5-3B)).

---

## Exemple

Pour un modèle tel que [deepseek-llm-7b-chat-rk3588-1.1.1](https://huggingface.co/c01zaut/deepseek-llm-7b-chat-rk3588-1.1.1), créez le fichier `~/RKLLAMA/models/deepseek-llm-7b-chat-rk3588-w8a8-opt-0-hybrid-ratio-0.5/Modelfile` avec ce contenu :

```env
FROM="deepseek-llm-7b-chat-rk3588-w8a8-opt-0-hybrid-ratio-0.5.rkllm"
HUGGINGFACE_PATH="c01zaut/deepseek-llm-7b-chat-rk3588-1.1.1"
SYSTEM=""
TEMPERATURE=1.0
```

Lancez ensuite le modèle :

```bash
rkllama_client run deepseek-llm-7b-chat-rk3588-w8a8-opt-0-hybrid-ratio-0.5
```

Les logs du serveur afficheront :

```bash
FROM: deepseek-llm-7b-chat-rk3588-w8a8-opt-0-hybrid-ratio-0.5.rkllm
HuggingFace Path: c01zaut/deepseek-llm-7b-chat-rk3588-1.1.1
```

---

## En Résumé

- **Nouvelle organisation** : Chaque modèle dispose désormais de son propre dossier avec un Modelfile et le fichier `.rkllm` à l'intérieur.
- **Déplacement manuel** : Créez le dossier de chaque modèle existant et déplacez-y son fichier `.rkllm`.
- **Création du Modelfile** : Si le Modelfile n'est pas présent, créez-le dans le dossier du modèle (cette opération est nécessaire une seule fois pour chaque modèle mis à jour).
- **Intégration avec HuggingFace** : Le tokenizer et le chattemplate proviennent du dossier `tokenizer/` du modèle quand il existe ; sinon ils sont téléchargés une seule fois depuis le chemin HuggingFace et enregistrés dans ce dossier. `HUGGINGFACE_PATH` est obligatoire dans les deux cas.
  
Prenez en compte ces informations si vous avez des modèles installés avant la version 0.0.3.
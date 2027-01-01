# RKLLama : Serveur et Client LLM pour Rockchip 3588/3576

### Version : 0.0.1

---

Démo vidéo : [youtube](https://www.youtube.com/watch?v=Kj8U1OGqGPc)

English version : [cliquer ici](../README.md)


## Aperçu
Un serveur permettant d'exécuter et d'interagir avec des modèles LLM optimisés pour les plateformes Rockchip RK3588(S) et RK3576. La différence avec d'autres logiciels similaires tels que [Ollama](https://ollama.com) ou [Llama.cpp](https://github.com/ggerganov/llama.cpp) est que RKLLama permet l'exécution des modèles sur le NPU.

* Version `Lib rkllm-runtime` : V1.3.1.
* Testé sur un `Orange Pi 5 Pro (16 Go de RAM)`.

## Structure des fichiers
- **`./models`** : contient vos modèles rkllm.  
- **`./lib`** : bibliothèque C++ `rkllm` utilisée pour l'inférence et `fix_freqence_platform`.  
- **`./app.py`** : serveur API Rest.  
- **`./client.py`** : client pour interagir avec le serveur.  

## Versions de Python supportées :
- Python 3.8 à 3.12

## Matériel et environnement testés
- **Matériel** : Orange Pi 5 Pro : (Rockchip RK3588S, NPU 6 TOPS).  
- **OS** : [Ubuntu 24.04 arm64.](https://joshua-riek.github.io/ubuntu-rockchip-download/)

## Principales fonctionnalités
- **Exécution des modèles sur le NPU.**
- **Compatibilité partielle avec l'API Ollama** - Support principal pour les endpoints `/api/chat` et `/api/generate`.
- **Appel d'Outils/Fonctions** - Support complet des appels d'outils avec plusieurs formats LLM (Qwen, Llama 3.2+, autres).
- **Téléchargement direct des modèles depuis Huggingface.**  
- **Inclut une API REST avec documentation.**  
- **Liste des modèles disponibles.**  
- **Chargement et déchargement dynamique des modèles.**  
- **Requêtes d'inférence.**  
- **Modes streaming et non-streaming.**  
- **Historique des messages.**

## Documentation

- Client : [Guide d'installation](#installation).  
- API REST : [Documentation en anglais](./api/english.md)  
- API REST : [Documentation en français](./api/french.md)
- API Ollama : [Guide de compatibilité](./api/ollama-compatibility.md)
- Appel d'Outils : [Guide d'appel d'outils/fonctions](./api/tools.md)  

## Installation
1. Téléchargez RKLLama :
```bash
git clone https://github.com/Ftelf/rkllama
cd rkllama
```

2. Installez RKLLama (environnement virtuel recommandé, par exemple conda, uv ou venv) :
```bash
python -m pip install .
```

### Mise à jour
Exécutez ces commandes dans le dossier `rkllama` de votre copie du dépôt, dans le même environnement virtuel. Redémarrez ensuite le serveur.

Si `git remote -v` affiche un autre dépôt que `Ftelf/rkllama`, remplacez votre copie au lieu de la mettre à jour :
1. Arrêtez le serveur. Avec Docker Compose, exécutez `docker compose down`. Cela supprime le conteneur : copiez d'abord un `rkllama.ini` qui n'existe que dans le conteneur.
2. Renommez l'ancien dossier, par exemple en `rkllama-old`.
3. Clonez ce dépôt et installez-le. Si votre environnement virtuel était dans l'ancien dossier, créez-en un nouveau.
4. Déplacez vos modèles et votre `rkllama.ini` vers la nouvelle installation. Ils peuvent être dans l'ancienne copie, dans le paquet Python installé, ou dans le dossier indiqué avec `--models`. Docker écrit les modèles en tant que root, donc le déplacement peut nécessiter `sudo`.
5. Comparez le nouveau dossier de modèles avec l'ancien. Supprimez l'ancien dossier seulement quand la nouvelle installation a tous vos modèles et votre configuration.

Installation avec pip :
```bash
git pull
python -m pip install .
```
Avec Docker Compose :
```bash
git pull
docker compose up --build --detach --remove-orphans
```
Le [README](../README.md#docker-installation) (en anglais) décrit l'installation avec Docker et ses ports.

## Utilisation

### Démarrer le serveur
*Si le serveur démarre en tant que root, il règle la fréquence du NPU.*
1. Lancez le serveur :
```bash
rkllama_server --models <dossier_des_modèles>
```
Un chemin relatif part du répertoire courant.

**Résultat :**
![Image](./ressources/server.png)

### Démarrer le client
1. Commande pour lancer le client :
```bash
rkllama_client
```
ou 
```bash
rkllama_client help
```
**Résultat :**
```
Available commands:
help                     : Displays this help menu.
list                     : Lists all available models on the server.
info <model_name>        : Show informations for a specific model.
pull [<owner>/<repo>/[<folder>/]<file>/<model_name>] : Downloads a model via a file from Hugging Face. Asks for each part if you give none.
rm <model_name>          : Remove the model.
load <model_name>        : Loads a specific model.
unload <model_name>      : Unloads a specific model.
ps                       : List running models in the server.
run <model_name>         : Enters conversation mode with the model.
Options:
--host=<host>            : Host of the server (default: 127.0.0.1).
--port=<port>            : Port of the server (default: the port in the configuration).
To start the server, run rkllama_server.
```

2. Voir les modèles disponibles :
```bash
rkllama_client list
```
**Résultat :**
![Image](./ressources/list.png)

3. Exécuter un modèle :
```bash
rkllama_client run <nom_du_modèle>
```
**Résultat :**
![Image](./ressources/launch_chat.png)

Ensuite, commencez à discuter *( **mode verbeux** : affiche l'historique formaté et les statistiques )*  
![Image](./ressources/chat.gif)

## Ajouter un modèle (`fichier.rkllm`)

### **Utiliser la commande `rkllama_client pull`**
Vous pouvez télécharger et installer un modèle depuis la plateforme Hugging Face avec la commande suivante :

```bash
rkllama_client pull nom_utilisateur/id_repo/fichier_modele.rkllm/nom_personnalise_modele
```

Si le fichier est dans un dossier du dépôt, écrivez le dossier avant le fichier :

```bash
rkllama_client pull nom_utilisateur/id_repo/dossier/fichier_modele.rkllm/nom_personnalise_modele
```

Sinon, vous pouvez exécuter la commande de manière interactive :

```bash
rkllama_client pull
ID du dépôt (exemple : punchnox/Tinnyllama-1.1B-rk3588-rkllm-1.1.4) : <votre réponse>
Fichier (exemple : TinyLlama-1.1B-Chat-v1.0-rk3588-w8a8-opt-0-hybrid-ratio-0.5.rkllm) : <votre réponse>
Nom personnalisé du modèle (exemple : tinyllama-chat:1.1b) : <votre réponse>
```

Cela téléchargera automatiquement le fichier modèle spécifié et le préparera pour une utilisation avec RKLLAMA.

*Exemple avec Qwen2.5 3b de [c01zaut](https://huggingface.co/c01zaut) : https://huggingface.co/c01zaut/Qwen2.5-3B-Instruct-RK3588-1.1.4*  
![Image](./ressources/pull.png)

---

### **Installation manuelle**
1. **Téléchargez le modèle**  
   - Téléchargez les modèles `.rkllm` directement depuis [Hugging Face](https://huggingface.co).  
   - Alternativement, convertissez un modèle Hugging Face sur un PC ou un Mac avec le [convertisseur](../converter/README.md) (documentation en anglais). Il télécharge le modèle, le convertit et écrit un dossier de modèle complet avec le `Modelfile`. Copiez ce dossier dans le répertoire `models` et ignorez l'étape 2.  

2. **Placez le modèle**  
   - Créez le répertoire `models` sur votre système.
   - Créez un sous-répertoire avec le nom du modèle.
   - Placez les fichiers `.rkllm` dans ce sous-répertoire.
   - Créez un fichier `Modelfile` et ajoutez ceci :

   ```env
    FROM="fichier.rkllm"
    HUGGINGFACE_PATH="dépôt_huggingface"
    SYSTEM="Votre prompt système"
    TEMPERATURE=1.0
    ```

   Exemple de structure de répertoire :
   ```
   ~/RKLLAMA/models/
       └── TinyLlama-1.1B-Chat-v1.0
           |── Modelfile
           └── TinyLlama-1.1B-Chat-v1.0.rkllm
   ```

   *`SYSTEM` est le prompt système par défaut des requêtes de chat et de génération envoyées au modèle. Une requête le remplace avec un champ `system` non vide ou avec un message `system` au début. Remplacez le texte de l'exemple ci-dessus par votre prompt ou par `""` (pas de prompt par défaut). Sinon, le texte de l'exemple entre dans le prompt de chaque requête qui n'a pas son propre prompt système. Détails : [Guide de compatibilité](./api/ollama-compatibility.md), section "System prompt" (en anglais).*

   *`HUGGINGFACE_PATH` nomme le dépôt Hugging Face du tokenizer et du template de chat. Vous pouvez utiliser un autre dépôt que celui du modèle, si son tokenizer est compatible et si son template de chat vous convient. Le téléchargement d'un fichier `.rkllm` avec `pull` télécharge aussi le tokenizer et l'enregistre dans un répertoire `tokenizer/` du répertoire du modèle. Pour un modèle que vous copiez dans le répertoire des modèles, ou si le téléchargement du tokenizer a échoué pendant le `pull`, la première requête de chat, de génération ou d'embedding le fait. Si le téléchargement échoue pendant la requête, une requête de chat ou de génération renvoie une erreur, et une requête d'embedding s'exécute sans contrôle de la longueur de l'entrée. Si rkllama ne peut pas enregistrer le tokenizer, par exemple parce que le disque est plein, la requête fonctionne quand même, et un chargement ultérieur télécharge le tokenizer à nouveau.*

   *Si le répertoire `tokenizer/` existe, il est utilisé à la place du téléchargement, et le tokenizer n'a pas besoin de connexion internet. Si vous le créez vous-même, il doit contenir les fichiers du tokenizer du dépôt Hugging Face, y compris le template de chat : sans template de chat, le prompt ne peut pas être construit, sauf pour un modèle avec un renderer (voir `RENDERER` ci-dessous). `HUGGINGFACE_PATH` reste obligatoire dans le `Modelfile`, même si `tokenizer/` existe : sans lui, le modèle ne se charge pas. Une ancienne version de rkllama pouvait laisser un répertoire `tokenizer/` incomplet si le serveur s'arrêtait pendant l'enregistrement : si le tokenizer d'un modèle ne se charge pas, supprimez ce répertoire, et la requête suivante télécharge le tokenizer à nouveau.*

   *rkllama n'exécute jamais le code Python d'un tokenizer. Un modèle dont le tokenizer a son propre code a besoin d'un fichier `tokenizer.json` (section "Tokenizers with their own code" du [Guide de compatibilité](./api/ollama-compatibility.md)).*

   *`PARSER` sélectionne le parser qui sépare le raisonnement, le texte et les appels d'outils d'une réponse. rkllama a le parser `qwen3.5`, aussi sous les noms `qwen4` et `ornith`. Sans cette ligne, rkllama le sélectionne pour un modèle Qwen3.5 à partir de `tokenizer/config.json`. Si le répertoire `tokenizer/` d'un modèle Qwen3.5 n'a pas de fichier `config.json`, ajoutez la ligne `PARSER=qwen3.5`. Détails : [Guide de compatibilité](./api/ollama-compatibility.md), section "Answer parsers" (en anglais).*

   *`RENDERER` sélectionne le renderer qui écrit le prompt à la place du template de chat. rkllama a le renderer `qwen3.5`. Sans cette ligne, rkllama le sélectionne pour Qwen3.5, Qwen3.6 et Qwen3-Next à partir de `tokenizer/config.json`. `RENDERER=none` revient au template de chat, par exemple si vous l'avez modifié. Détails : [Guide de compatibilité](./api/ollama-compatibility.md), section "Prompt of Qwen3.5 (renderer)" (en anglais).*

## Désinstallation

1. Supprimez le paquet Python rkllama :
    ```bash
    python -m pip uninstall rkllama
    ```

Le dossier des modèles reste.

---

Moniteur système :


---

## Auteur :
[notpunchnox](https://github.com/notpunchnox/rkllama)

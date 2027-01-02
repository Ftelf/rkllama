# **Documentation de l'API REST - RKLLama**

## **Base URL**

```
http://localhost:8080/
```

---

## **Mémo rapide**
### Commandes principales :
- **Lister les modèles disponibles** : `GET /models`  
- **Charger un modèle** : `POST /load_model`  
- **Décharger le modèle** : `POST /unload_model`  
- **Obtenir les modèles chargés** : `GET /current_models`  
- **Télécharger un modèle depuis Hugging Face** : `POST /pull`  
- **Supprimer un modèle** : `DELETE /rm`

---

## **Endpoints de l'API**

### **1. GET /models**
#### **Description**
Retourne la liste des modèles disponibles dans le répertoire `~/RKLLAMA/models`.

La requête ne modifie aucun fichier. Un fichier `.rkllm` ou `.gguf` placé directement dans le répertoire des modèles n'est pas dans la liste. Chaque modèle a besoin de son propre dossier : `<models>/<nom du modèle>/<fichier>`. À son démarrage, le serveur écrit dans son journal un avertissement qui nomme les fichiers sans dossier.

#### **Requête**
```http
GET /models
```

#### **Réponse**
- **Code 200** : Liste des modèles disponibles.
  ```json
  {
    "models": [
      "qwen2.5:3b",
      "tinyllama-chat:1.1b",
      "qwen3.5-4b:q8_0"
    ]
  }
  ```

- **Code 500** : Répertoire introuvable.
  ```json
  {
    "error": "The models directory is not found."
  }
  ```

#### **Exemple**
```bash
curl -X GET http://localhost:8080/models
```

---

### **2. POST /load_model**
#### **Description**
Charge un modèle spécifique dans la mémoire.

#### **Requête**
```http
POST /load_model
Content-Type: application/json
```

##### **Paramètres**
```json
{
  "model_name": "qwen2.5:3b"
}
```

- `model_name` (obligatoire) : le modèle à charger. C'est le nom du dossier du modèle.
- `from` et `huggingface_path` (facultatifs, les deux ou aucun) : le nom du fichier `.rkllm` et le dépôt Hugging Face du tokenizer. Avec les deux, le serveur écrit un nouveau `Modelfile` pour un modèle `.rkllm` à partir de ces valeurs et des réglages par défaut (il remplace un `Modelfile` existant), puis charge le modèle. N'en envoyer qu'une seule donne un 400. Deux valeurs `null` équivalent à aucune.

#### **Réponse**
- **Code 200** : Modèle chargé avec succès.
  ```json
  {
    "message": "Model <model_name> loaded successfully."
  }
  ```

- **Code 200** : Le modèle est déjà chargé ; rien n'est fait.
  ```json
  {
    "error": "A model is already loaded. Nothing to do."
  }
  ```

- **Code 400** : Le corps est un JSON invalide, est vide ou n'est pas un objet JSON.
  ```json
  {
    "error": "Request body must be a JSON object"
  }
  ```

- **Code 400** : `model_name` est absent ou null.
  ```json
  {
    "error": "Please enter the name of the model to be loaded."
  }
  ```

- **Code 400** : Le nom n'est pas un texte, est vide, `.` ou `..`, contient un caractère de contrôle (par exemple un saut de ligne ou un octet NUL) ou plus d'un `/`, dépasse 255 octets en UTF-8, ou n'est pas encodable, comme un surrogate isolé. `library/m` est le modèle `m` (`model_naming.md`, section "Optional namespace").
  ```json
  {
    "error": "Invalid model name"
  }
  ```

- **Code 400** : Une seule des clés `from` et `huggingface_path` est envoyée. L'erreur nomme la clé manquante ; rien n'est chargé ni écrit.
  ```json
  {
    "error": "Missing 'huggingface_path': send both 'from' and 'huggingface_path', or neither."
  }
  ```

- **Code 400** : `from` ou `huggingface_path` n'est pas un texte, est vide ou ne contient que des espaces, ou contient un saut de ligne, un autre caractère non imprimable, un `"` ou un `\`. L'erreur nomme la clé ; rien n'est chargé ni écrit.
  ```json
  {
    "error": "Invalid 'from': send a text on one line without a double quote or a backslash."
  }
  ```

- **Code 400** : `from`, ou `FROM` du `Modelfile`, ne nomme pas un fichier `.rkllm` du répertoire du modèle ou d'un de ses sous-répertoires. Un chemin absolu et un chemin avec une partie `..` sont refusés. Un lien symbolique dans le répertoire du modèle est accepté. Un `Modelfile` existant reste inchangé.
  ```json
  {
    "error": "No .rkllm file 'model.rkllm' in '<model_name>' directory."
  }
  ```

- **Code 400** : Le chargement a échoué. Le texte `error` en donne la raison : pas de `Modelfile` (et pas de `from` / `huggingface_path`), pas de `FROM` ou de `HUGGINGFACE_PATH` dans le `Modelfile`, ou le modèle n'a pas pu être chargé en mémoire.

- **Code 404** : Le répertoire du modèle n'existe pas (ou est un simple fichier), ou le nom a un autre espace de noms que `library`, par exemple `alice/m`. L'erreur contient le nom tel que la requête l'a envoyé.
  ```json
  {
    "error": "model '<model_name>' not found"
  }
  ```

- **Code 404** : Le répertoire du modèle et ses sous-répertoires n'ont pas de fichier `.rkllm`, `.gguf`, `.rknn` ou `.onnx`.
  ```json
  {
    "error": "Model file not found in '<model_name>' directory"
  }
  ```

- **Code 503** : Des modèles avec des requêtes en cours occupent tous les emplacements de modèle, et aucun ne s'est libéré dans le délai `max_seconds_waiting_worker_response`.
  ```json
  {
    "error": "Cannot load model '<model_name>': all <n> model slots (max_number_models_loaded_in_memory) are taken by models with running requests, waited <seconds> seconds. Try again later."
  }
  ```

#### **Exemple**
```bash
curl -X POST http://localhost:8080/load_model \
-H "Content-Type: application/json" \
-d '{"model_name": "qwen2.5:3b"}'
```

---

### **3. POST /unload_model**
#### **Description**
Décharge le modèle actuellement chargé. Si le modèle a des requêtes en cours, l'appel attend leur fin, au plus `max_seconds_waiting_worker_response` secondes (section `[model]` de la configuration), puis arrête le modèle. Une requête encore en cours à ce moment est interrompue. `POST /unload_models` (tous les modèles), `DELETE /rm` et `DELETE /api/delete` (avant la suppression des fichiers) et une requête `/api/generate` sans prompt (le déchargement d'Ollama) se comportent de la même façon.

Si le modèle est en cours de chargement, ces appels attendent aussi la fin du chargement et de la requête qui l'a causé. Si le processus du modèle démarre déjà quand la limite est atteinte, le modèle est arrêté juste après le chargement. Un chargement qui attend encore à ce moment, un autre chargement ou un domaine NPU libre, n'est pas arrêté : le modèle peut être chargé après la réponse. Une suppression retire alors les fichiers avant que ce chargement les lise. Seul `POST /unload_model` n'attend pas un chargement : il répond HTTP 400, car le modèle n'est pas encore chargé.

#### **Requête**
```http
POST /unload_model
Content-Type: application/json
```

##### **Paramètres**
```json
{
  "model_name": "qwen2.5:3b"
}
```

- `model_name` (obligatoire) : le modèle à décharger. S'il est absent, `model` est lu.

#### **Réponse**
- **Code 200** : Succès.
  ```json
  {
    "message": "Model <name> successfully unloaded!"
  }
  ```

- **Code 400** : La requête n'a pas de nom de modèle.
  ```json
  {
    "error": "Please enter the name of the model to be unloaded."
  }
  ```

- **Code 400** : Le modèle n'est pas chargé. C'est aussi la réponse pour un modèle qui n'existe pas.
  ```json
  {
    "error": "No model <name> are currently loaded."
  }
  ```

- **Code 400** : Le nom est invalide, comme pour `/load_model`.
  ```json
  {
    "error": "Invalid model name"
  }
  ```

- **Code 404** : Le nom a un autre espace de noms que `library`. `library/m` est le modèle `m`, et les deux textes ci-dessus qui ont `<name>` l'affichent comme `m`.
  ```json
  {
    "error": "model 'alice/m' not found"
  }
  ```

#### **Exemple**
```bash
curl -X POST http://localhost:8080/unload_model \
-H "Content-Type: application/json" \
-d '{"model_name": "qwen2.5:3b"}'
```

`/api/generate` sans `prompt` et `/api/chat` sans `messages` déchargent aussi le modèle, si `keep_alive` vaut `0`. Sans `keep_alive`, ils le chargent. Détails, aussi pour les autres valeurs de `keep_alive` : `ollama-compatibility.md`, sections "Load or unload a model" et "How long a model stays loaded".

---

### **4. GET /current_models**
#### **Description**
Retourne les modèles actuellement chargés en mémoire. `GET /api/ps` renvoie la même réponse.

#### **Requête**
```http
GET /current_models
```

#### **Réponse**
- **Code 200** : Succès. La liste `models` est vide quand aucun modèle n'est chargé.
  ```json
  {
    "models": [
      {
        "name": "qwen2.5:3b",
        "model": "qwen2.5:3b",
        "size": 3606720000,
        "size_vram": 3606720000,
        "digest": "4c1f0e6a9b7d25838e0c5fd1a2b6937740d8e5c1f3a96b2e7d04c8515ea3f96b",
        "details": {
          "parent_model": "",
          "format": "rkllm",
          "family": "llama",
          "families": ["llama"],
          "parameter_size": "3B",
          "quantization_level": "Q8_0"
        },
        "expires_at": "2026-12-07T11:30:00.000+01:00",
        "context_length": 4096,
        "loaded_at": "2026-12-07T11:00:00.000+01:00",
        "base_domain_id": [0],
        "last_call": "2026-12-07T11:00:00.000+01:00",
        "loaded_by": "curl/8.5.0"
      }
    ]
  }
  ```

#### **Exemple**
```bash
curl -X GET http://localhost:8080/current_models
```

---

### **5. POST /pull**
#### **Description**
Télécharge et installe un modèle depuis Hugging Face.

#### **Requête**
```http
POST /pull
Content-Type: application/json
```

##### **Paramètres**
```json
{
  "model": "<propriétaire>/<dépôt>/[<dossier>/]<fichier>[/<nom personnalisé>]",
  "model_name": "<nom personnalisé>"
}
```
- `model` : obligatoire. Chemin Hugging Face `<propriétaire>/<dépôt>/[<dossier>/]<fichier>`. Le dépôt est formé des deux premiers segments. Le fichier est le premier segment suivant qui se termine par `.rkllm`, `.gguf` ou `.rknn` (en minuscules seulement), et il peut être dans un ou plusieurs dossiers. Le répertoire du modèle reçoit le fichier sans le dossier.
- `model_name` : facultatif. Nom du répertoire du modèle. Par défaut : le texte après `<fichier>/` dans `model`, ou le nom du fichier s'il n'y en a pas. Le nom peut commencer par `library/`, mais pas par un autre espace de noms (`model_naming.md`, section "Optional namespace"). `model_name` l'emporte.

Si le serveur a un jeton Hugging Face (par exemple `HF_TOKEN` dans son environnement), le téléchargement l'utilise. Chaque client qui peut joindre le serveur peut donc télécharger chaque fichier auquel ce jeton donne accès, même depuis un dépôt privé ou à accès restreint. Avec `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` dans l'environnement du serveur, le téléchargement n'envoie aucun jeton.

#### **Réponse**
- **Code 200** : Téléchargement en cours. Le serveur envoie ces lignes en anglais :
```txt
Downloading <file> (<size> MB)...
<progress>%
```
Une ligne pour chaque pour cent entier. `<file>` est le chemin dans le dépôt, avec le dossier.

Après un fichier `.rkllm`, le serveur télécharge aussi le tokenizer, si le modèle n'a pas de dossier `tokenizer/`. Ces lignes peuvent suivre (en anglais, telles que le serveur les envoie), et aucune n'est une erreur :
```txt
tokenizer repository: <repository>
'<owner>/<repo>' has no tokenizer files, and its model card does not name exactly one base model. Set HUGGINGFACE_PATH in the Modelfile of '<custom name>'
the tokenizer of <repository> could not be downloaded or saved. The first request tries again. If that fails too, set HUGGINGFACE_PATH in the Modelfile of '<custom name>'
the existing tokenizer/ of '<custom name>' stays
```

- **Code 200 avec une ligne `Error`** : les erreurs arrivent sous forme de lignes de texte dans la même réponse 200, jamais avec un code 400 (un corps qui n'est pas un objet JSON échoue avec un code 500). Lignes possibles (en anglais, telles que le serveur les envoie) :
```txt
Error: Model not specified.
Error: Invalid path '<model>'
Error: <message>
Error: Unable to retrieve file size.
Error during download: <message>
```
Si Hugging Face refuse le téléchargement, `<message>` nomme le fichier, le dépôt et le code HTTP. Pour une erreur inattendue, c'est un texte fixe, et la cause est dans le journal du serveur.

Si le téléchargement du fichier modèle échoue, si son SHA-256 est faux ou si le client se déconnecte pendant ce téléchargement, un modèle existant du même nom ne change pas. Le prochain pull du même fichier continue un téléchargement interrompu. Des pulls du même fichier en même temps partagent un seul téléchargement. Si le pull réussit, il remplace un fichier du même nom et écrit un nouveau Modelfile. Un fichier `.rknn` garde un Modelfile existant. Si un fichier `.rkllm` a un autre nom que le `FROM=` de l'ancien Modelfile, le téléchargement renomme `tokenizer/` en `tokenizer.old-<numéro>`. Les autres fichiers du dossier du modèle restent. Détails dans `ollama-compatibility.md`, section "Pull a model".

#### **Exemple**
```bash
curl -X POST http://localhost:8080/pull \
-H "Content-Type: application/json" \
-d '{"model": "<propriétaire>/<dépôt>/<fichier>", "model_name": "<nom personnalisé>"}'
```

`POST /api/pull` fait le même téléchargement, mais répond avec les objets JSON et les codes d'erreur d'Ollama. Détails dans `ollama-compatibility.md`, section "Pull a model".

---

### **6. DELETE /rm**
#### **Description**
Supprime un modèle spécifique. Un modèle chargé est d'abord déchargé, comme par `POST /unload_model` : l'appel attend la fin de ses requêtes en cours. Si le modèle est en cours de chargement, l'appel attend aussi la fin du chargement.

Si le répertoire du modèle est un lien symbolique, `DELETE /rm` et `DELETE /api/delete` suppriment seulement le lien, même quand sa cible est absente. Les fichiers derrière le lien restent, donc la suppression ne libère pas leur espace disque.

#### **Requête**
```http
DELETE /rm
Content-Type: application/json
```

##### **Paramètres**
```json
{
  "model": "qwen2.5:3b"
}
```

#### **Réponse**
- **Code 200** : Succès.
  ```json
  {
    "message": "The model has been successfully deleted!"
  }
  ```

- **Code 400** : Le nom n'est pas un texte, est vide, `.` ou `..`, contient un caractère de contrôle (par exemple un saut de ligne ou un octet NUL) ou plus d'un `/`, dépasse 255 octets en UTF-8, ou n'est pas encodable, comme un surrogate isolé. `library/m` est le modèle `m` (`model_naming.md`, section "Optional namespace").
  ```json
  {
    "error": "Invalid model name"
  }
  ```

- **Code 404** : Modèle introuvable, ou le nom a un autre espace de noms que `library`, par exemple `alice/m`. L'erreur contient le nom tel que la requête l'a envoyé.
  ```json
  {
    "error": "model '{model}' not found"
  }
  ```

#### **Exemple**
```bash
curl -X DELETE http://localhost:8080/rm \
-H "Content-Type: application/json" \
-d '{"model": "qwen2.5:3b"}'
```

---

## **Appel d'Outils/Fonctions**

RKLLama prend en charge une fonctionnalité complète d'appel d'outils avec une compatibilité totale avec l'API Ollama. Les outils permettent aux modèles d'appeler des fonctions externes avec des paramètres structurés.

### **Endpoints Supportés**
- **`/api/chat`** - Support complet des appels d'outils  
- **`/api/generate`** - Détection d'outils dans le texte généré

### **Requête Basique d'Appel d'Outil**

```bash
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5:3b",
    "stream": false,
    "messages": [
      {"role": "user", "content": "Quel temps fait-il à Paris ?"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "obtenir_meteo_actuelle",
          "description": "Obtenir la météo actuelle dans un lieu donné",
          "parameters": {
            "type": "object",
            "properties": {
              "lieu": {
                "type": "string",
                "description": "La ville et le département, ex: Paris, Ile-de-France"
              },
              "format": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"],
                "description": "Unité de température à utiliser"
              }
            },
            "required": ["lieu"]
          }
        }
      }
    ]
  }'
```

### **Format de Réponse des Appels d'Outils**

Quand un modèle appelle un outil, la réponse inclut `tool_calls` :

```json
{
  "model": "qwen2.5:3b",
  "created_at": "2024-12-21T10:30:00.000Z",
  "message": {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {
        "id": "call_3f9a2c71",
        "function": {
          "index": 0,
          "name": "obtenir_meteo_actuelle",
          "arguments": {
            "lieu": "Paris, FR",
            "format": "celsius"
          }
        }
      }
    ]
  },
  "done_reason": "stop",
  "done": true
}
```

### **Compatibilité des Modèles**

| Type de Modèle | Format | Niveau de Support |
|-----------------|--------|-------------------|
| **Qwen 2.5+** | Balises `<tool_call></tool_call>` | ✅ Natif |
| **Qwen3.5** | `<tool_call>` avec XML `<function=...>` | ✅ Natif |
| **Granite 4.2** | `<tool_call>` avec XML `<function=...>` | ✅ Natif |
| **Llama 3.2+** | Objet JSON sans balise | ⚠️ Pas de texte avant l'appel. Un deuxième appel peut rester du texte |
| **Autres LLMs** | Objet JSON sans balise | ⚠️ Comme Llama 3.2. Les appels dans des balises que rkllama ne connaît pas, par exemple celles de Gemma 4, restent du texte (voir `ollama-compatibility.md`, section "Answer parsers") |

### **Fonctionnalités**

- **Forme d'un appel selon le template de chat** du modèle, d'après les règles d'Ollama (`tools.md`, section "Models without an Answer Parser")
- **Support du streaming** - les appels d'outils fonctionnent en mode streaming et non-streaming
- **Normalisation des formats** - gère automatiquement `parameters` vs `arguments`
- **Appels d'outils multiples** dans une seule réponse
- **Prise en compte du raisonnement** - avec le raisonnement activé (thinking), le texte de raisonnement est envoyé à part de la réponse et les appels ne sont cherchés que dans la réponse. Un appel esquissé pendant le raisonnement n'est pas un appel, sauf pour un modèle avec le parser de réponse `qwen3.5`
- **Parser de réponse** - la ligne `PARSER=qwen3.5` du Modelfile, ou le fichier `tokenizer/config.json` d'un modèle Qwen3.5, sélectionne le parser d'Ollama pour cette famille. Les noms `qwen4` et `ornith` sélectionnent le même parser. `/api/show` donne son nom dans `parser`. Détails : `ollama-compatibility.md`, section "Answer parsers"
- **Prompt de Qwen3.5** - rkllama écrit le prompt de Qwen3.5, Qwen3.6 et Qwen3-Next comme le renderer d'Ollama. Un dernier message de l'assistant est donc continué. La ligne `RENDERER=qwen3.5` du Modelfile le sélectionne, et `RENDERER=none` revient au template de chat. Détails : `ollama-compatibility.md`, section "Prompt of Qwen3.5 (renderer)"

### **Sortie du Raisonnement**

Avec le raisonnement activé (thinking), `/api/chat` et `/api/generate` envoient le texte de raisonnement à part de la réponse, comme Ollama : dans `message.thinking` sur `/api/chat` et dans `thinking` sur `/api/generate`, dans une réponse sans streaming et dans chaque morceau de flux qui porte du raisonnement. Le champ est omis quand il n'y a pas de raisonnement. `content` (`response` sur `/api/generate`) ne contient que la réponse, et les balises `<think>` et `</think>` du raisonnement ne sont pas envoyées. Le raisonnement commence quand le prompt se termine par `<think>` ou quand le modèle écrit `<think>` en premier. Un modèle qui n'écrit pas `<think>` après un prompt qui ne se termine pas par `<think>` ne donne qu'une réponse. Avec le raisonnement désactivé, rien ne change.

```json
{
  "model": "qwen3.5:2b",
  "message": {
    "role": "assistant",
    "content": "Il fait beau à Paris.",
    "thinking": "L'utilisateur demande la météo à Paris."
  },
  "done_reason": "stop",
  "done": true
}
```

Sur `/v1/chat/completions` le raisonnement est `reasoning`, dans `message` et dans chaque `delta` du flux. `/v1/completions` laisse le raisonnement hors de `text`. Détails : `ollama-compatibility.md`, section "Thinking".

Pour la documentation complète, des exemples et le dépannage, voir le [Guide d'Appel d'Outils](./tools.md).

---

### **7. GET /**
#### **Description**
Répond `Ollama is running` en texte brut, comme Ollama. Un client peut l'utiliser pour vérifier que le serveur fonctionne. `HEAD /` répond avec le même code, sans corps.

#### **Réponse**
- **Code 200** (`Content-Type: text/plain; charset=utf-8`) :
  ```text
  Ollama is running
  ```

#### **Exemple**
```bash
curl -X GET http://localhost:8080/
```

---

## **Gestion des erreurs**
- **400** : Erreur liée à une mauvaise requête, par exemple un prompt plus long que le contexte du modèle (aussi avec des images), une entrée d'embedding plus longue que le contexte avec `"truncate": false`, ou un contexte trop court pour une entrée d'embedding (détails dans `ollama-compatibility.md`, section "Embedding input longer than the context"), des identifiants de tokens à la place du texte (`ollama-compatibility.md`, section "Token ids as input"), une valeur `truncate`, `dimensions` ou `encoding_format` invalide dans une requête d'embedding, ou un vecteur d'embedding avec NaN ou Inf (`ollama-compatibility.md`, section "Fields of the embed routes"), une valeur `keep_alive` invalide sur une route qui lit ce champ (`ollama-compatibility.md`, section "How long a model stays loaded"), un `prompt` qui n'est pas un texte sur `/api/generate` (`ollama-compatibility.md`, section "Load or unload a model"), pour un modèle `.rkllm` un message de chat dont `content`, `role` ou `images` est d'un mauvais type, sur `/v1/chat/completions` aussi un message sans `content` et sans `tool_calls`, ou une partie de `content` qui n'est ni un texte ni une image, un `system` qui n'est ni un texte ni null ou un `images` qui n'est ni une liste de textes ni null sur `/api/chat` ou `/api/generate` (`ollama-compatibility.md`, section "Fields of a chat message"), pour un modèle `.rkllm` un `images` à côté de `messages` sur `/api/chat` sans message `user` (`ollama-compatibility.md`, section "Place of an image in a chat"), une image qui n'est pas une donnée base64, par exemple un chemin de fichier ou une URL, sur `/v1/chat/completions` et `/v1/embeddings` pour un modèle `.gguf` aussi un son qui n'est pas une donnée base64 et toute vidéo (`ollama-compatibility.md`, section "Images, audio and video in a request"), pour un modèle `.gguf` un `content` ou un `system` qui n'est pas un texte sur `/api/chat` ou `/api/generate`, une image pour un modèle `.rkllm` sans encodeur de vision (`ollama-compatibility.md`, section "Errors on /v1"), une valeur `think` ou `reasoning_effort` invalide, un `reasoning` de message qui n'est ni une chaîne ni null sur `/v1/chat/completions`, un appel d'outil dont les `arguments` ne sont ni un objet JSON ni une chaîne qui en contient un, dans un message sur `/v1/chat/completions` (`ollama-compatibility.md`, section "Errors on /v1"), un `stream_options` invalide sur `/v1/chat/completions` ou `/v1/completions`, pour un modèle `.rkllm` un `response_format` invalide sur `/v1/chat/completions`, ou un schéma JSON dont la structure est incorrecte, dans `format` sur `/api/chat` et `/api/generate` ou dans `response_format` (`ollama-compatibility.md`, section "Ask for JSON"), un `options` qui n'est ni un objet ni null, une option numérique trop grande, ou un champ numérique d'un mauvais type sur `/v1` (`ollama-compatibility.md`, section "Number options of a request"), un `options.stop` qui n'est pas une liste de textes sur `/v1/embeddings`, pour un modèle `.rkllm` une liste `stop` dont un élément n'est pas un texte sur `/v1/completions` (`ollama-compatibility.md`, section "Stop texts"), un champ `prompt`, `size`, `n`, `seed`, `output_format`, `num_inference_steps` ou `guidance_scale` invalide sur `/v1/images/generations` (`ollama-compatibility.md`, section "Image generation", qui décrit aussi les autres champs), ou une demande de réflexion envoyée à un modèle qui ne sait pas réfléchir (`ollama-compatibility.md`, section "Thinking").
- **400 `Invalid model name`** : sur toutes les routes qui prennent un nom de modèle (chat, generate, embed, `/api/show`, `/load_model`, `/unload_model`, `/rm`, create, delete, `/api/pull`, `/v1/models/<id>`, les routes audio et image, et `GET /files/<model>/images/<file>`), quand l'espace de noms ou le nom du modèle n'est pas un simple nom de répertoire : `.`, `..`, vide, ou plus d'un `/`, ou quand l'un des deux contient un caractère de contrôle (par exemple un saut de ligne ou un octet NUL, `\u0000`), dépasse 255 octets (comptés en UTF-8, donc `é` compte double) ou ne peut pas être encodé (un surrogate isolé comme `\ud800`). `library/` devant le nom est accepté sur toutes ces routes sauf `GET /files`, et `library/m` est le modèle `m`. Avec un autre espace de noms, par exemple `alice/m`, create et le nom de modèle local d'un pull répondent ce 400, et les autres routes répondent 404 (`model_naming.md`, section "Optional namespace"). La requête est rejetée avant toute lecture, tout chargement ou toute écriture ; delete et `/rm` répondent donc 400, et non 404, pour un tel nom. `/pull` rejette de la même façon un nom de modèle local invalide, mais sans HTTP 400 : il répond 200 avec la ligne `Error: Invalid model name` dans le flux texte et ne télécharge rien.
- **400** sur `/api/create`, `/api/pull`, `/api/delete`, `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/v1/images/generations`, `/v1/audio/speech` et `/load_model` : `Request body must be a JSON object` pour un JSON invalide, un corps vide, un corps que le client a coupé ou un JSON qui n'est pas un objet (`/api/show` ne remplace plus `'` par `"`, donc un corps entre apostrophes est un JSON invalide) ; `Missing model name` (create, pull, delete et show) quand la requête n'a pas de nom de modèle utilisable. Ces quatre routes prennent `model`. Elles prennent l'ancien champ `name` seulement si `model` est absent, null ou un texte vide, comme dans Ollama. Un `model` d'un autre type, par exemple un nombre, répond 400 aussi avec un `name`. `/api/create` répond aussi 400 `Invalid Modelfile: missing FROM or HUGGINGFACE_PATH` quand `modelfile` est absent, null, n'est pas une chaîne, ou n'a pas de ligne `FROM=` ou pas de ligne `HUGGINGFACE_PATH=` avec une valeur ; rien n'est alors écrit. Il répond 400 `Invalid Modelfile: FROM must name a file in the model directory` et n'écrit rien quand `FROM` est un chemin absolu ou a une partie `..`, mais le fichier peut ne pas encore exister. Il répond 400 `Invalid Modelfile: the text cannot be encoded as UTF-8` et n'écrit rien quand le texte contient un surrogate isolé comme `\ud800`. `/api/create` ne lit que `model` (ou `name`) et `modelfile` : quand `modelfile` est absent, null, n'est pas une chaîne, est vide ou ne contient que des espaces, un champ Ollama non null qu'il n'implémente pas (`from`, `files`, `template`, `system`, `parameters`, `messages`, `license`, `quantize`, `renderer`, `parser`, `draft_files`, `draft_quantize`, `requires`, `capabilities`) répond à la place 400 `Unsupported field: <name>`, en nommant le premier dans cet ordre, et rien n'est écrit ; avec un `modelfile`, ces champs sont ignorés. `/api/pull` répond aussi 400 pour un nom du registre Ollama (moins de trois parties), pour un chemin sans fichier qui se termine par `.rkllm`, `.gguf` ou `.rknn`, et pour un chemin qui ne peut pas figurer dans un Modelfile ou qui a une partie `.` ou `..`. Pour un modèle `.rkllm`, `/api/generate` répond aussi 400 `raw must be a boolean`, et `raw mode does not support template, system, or context` quand une requête brute a une valeur dans un de ces champs. Pour un modèle `.rkllm`, `/api/generate` et `/v1/completions` répondent 400 `<model> does not support insert` quand `suffix` n'est pas vide, et `suffix must be a string` quand il n'est ni un texte ni null (`ollama-compatibility.md`, section "Text after the answer"). `/api/chat`, `/api/generate`, `/v1/chat/completions` et `/v1/completions` répondent 400 `stream must be a boolean` quand `stream` n'est ni un booléen ni null. Pour un modèle `.gguf`, cela ne vaut pas pour `/v1/chat/completions` ni pour `/v1/completions` avec un `prompt`, car rkllama envoie les champs de ces requêtes à llama-server sans changement. `/v1/audio/translations` répond 400 quand le modèle n'est pas un modèle Whisper. Les routes chat, generate et embed sous `/api` et `/v1` répondent 400 `"<model>" does not support chat` (ou `generate`, `embeddings`) pour un modèle RKNN. Les routes audio répondent 400 `"<model>" does not support speech` (ou `audio input`) pour un modèle `.rkllm` ou `.gguf`. `/v1/audio/speech` répond 400 quand `input` n'est pas un texte de 1 à 4 096 caractères, quand `voice` n'est pas un texte, quand `response_format` n'est pas `mp3`, `opus`, `aac`, `flac`, `wav` ou `pcm`, quand `response_format` a besoin de `ffmpeg` et que le serveur ne l'a pas (`ollama-compatibility.md`, section "Speech"), quand `speed` n'est pas un nombre de 0.25 à 4.0, ou quand `stream_format` n'est pas `audio`. Sauf pour `input`, null compte comme non envoyé. `/v1/audio/transcriptions` répond 400 quand `stream` est activé. Aucun modèle n'est alors chargé.
- **400** sur `/v1/audio/transcriptions` et `/v1/audio/translations` : `response_format "<value>" is not supported, use json or text` pour tout autre `response_format` que `json`, `text` ou une valeur vide. Ollama accepte aussi `verbose_json`, rkllama ne le prend pas encore en charge ([#512](https://github.com/Ftelf/rkllama/issues/512)). Pour un modèle Whisper, aussi une `language` que Whisper ne connaît pas. Sur `/v1/audio/transcriptions`, aussi tout `to_language`, et sur `/v1/audio/translations`, un `to_language` qui n'est pas l'anglais. Aussi un `file` qui est vide, qu'il est impossible d'ouvrir (utilisez WAV, FLAC, MP3 ou OGG), qui dure plus de 7 200 secondes, ou dont la fréquence d'échantillonnage dépasse 384 000 Hz. Aucun modèle n'est alors chargé. Détails dans `ollama-compatibility.md`, section "Transcription and translation".
- **400 `The final prompt has the text "<image>" <marks> time(s) for <images> image(s), but the RKLLM runtime needs it exactly once for each image. rkllama adds it to the message that has the image, but not to a raw prompt. The chat template can leave out a text with an image`** : une requête chat ou generate avec des images pour un modèle `.rkllm`. Le mot `<image>` dans tout texte qui entre dans le prompt compte aussi. Avec `"raw": true`, le client doit écrire un `<image>` par image dans le prompt. Le modèle est chargé, mais ne s'exécute pas. Détails dans `ollama-compatibility.md`, section "Images, audio and video in a request".
- **400 `Failed to load image`** et **400 `The image has <width>x<height> pixels, more than the limit of <limit> (max_image_pixels in the section [model])`** : une requête chat ou generate pour un modèle `.rkllm` avec une image qui ne peut pas être décodée, ou qui a trop de pixels. Le modèle est chargé, mais ne s'exécute pas. Détails dans `ollama-compatibility.md`, section "Images, audio and video in a request".
- **413** sur `/v1/audio/transcriptions` et `/v1/audio/translations` : un champ texte du formulaire dépasse 500 000 octets, ou le `file` dépasse 512 Mo. Aucun modèle n'est alors chargé.
- **403 `This origin is not allowed. To allow it, add it to the key origins in [server]`** : sur toutes les routes, quand l'en-tête `Origin` indique une origine web qui n'est pas autorisée. La route ne s'exécute pas. Détails dans `configuration.md`, section "Web Pages that Use the API".
- **404** : Ressource introuvable.  
- **404 `model '<name>' not found`** : `/api/show`, `/load_model`, les routes chat, generate et embed sous `/api` et `/v1`, et les routes audio et image sous `/v1`, quand le répertoire du modèle n'existe pas (ou est un simple fichier). Aussi `/api/delete` et `/rm`, quand le répertoire des modèles n'a rien avec ce nom. Aussi `/v1/models/<id>`, quand `/v1/models` ne liste pas le modèle. Aussi toutes ces routes et `/unload_model`, quand le nom a un autre espace de noms que `library`, par exemple `alice/m`. `<name>` est le nom tel que la requête l'a envoyé, par exemple `library/x`.
- **404 `Model file not found in '<name>' directory`** : `/load_model`, les routes chat, generate et embed sous `/api` et `/v1`, et les routes audio sous `/v1` (`/v1/audio/translations` seulement pour un modèle Whisper), quand le répertoire du modèle et ses sous-répertoires n'ont pas de fichier `.rkllm`, `.gguf`, `.rknn` ou `.onnx`. Aucun modèle n'est chargé. Aussi `/api/show`, quand il ne trouve pas de fichier `.rkllm` ou `.gguf`.
- **404** sur `/api/pull` : le fichier ou le dépôt n'existe pas chez Hugging Face, ou n'est pas accessible (HTTP 401, 403 ou 404 de Hugging Face).
- **404 `Image not found`** : `GET /files/<model>/images/<file>` quand le modèle n'a pas ce fichier image (fichier absent, répertoire, `.` ou `..`, nom contenant un octet NUL ou plus long que 255 octets), ou que le modèle n'a pas de répertoire ou pas de dossier `images/`. Un nom de modèle invalide donne le 400 ci-dessus, pas ce 404. La construction de cette URL à partir de l'en-tête `Host`, et le fait que les fichiers restent jusqu'à la suppression du modèle, sont décrits dans `ollama-compatibility.md`, section "Image generation".
- **499** : le client a fermé sa connexion avant la fin de la réponse, et la requête a été interrompue (requêtes de chat, de complétion et d'embedding des modèles rkllm : les requêtes sans streaming de `/api/chat`, `/api/generate`, `/v1/chat/completions` et `/v1/completions` ; en streaming seulement avant le premier token ; `/api/embed`, `/api/embeddings` et `/v1/embeddings`. Les modèles `.gguf` ne sont pas vérifiés. `/api/pull` avec `"stream": false` est vérifié aussi, et son téléchargement s'arrête si aucun autre pull n'a besoin du même fichier. `/v1/images/generations` est vérifié seulement jusqu'au début de sa première image). Un client qui a fermé seulement son côté d'envoi peut encore lire cette réponse ; détails dans `ollama-compatibility.md`, section "A client that disconnects before the answer is complete".
- **500** : Erreur interne au serveur. Aussi un nombre d'un mauvais type dans `options` sur les routes `/api`, par exemple `option "num_ctx" must be of type integer` (`ollama-compatibility.md`, section "Number options of a request"), pour un modèle `.rkllm` un `stop` dans `options` qui n'est ni une liste de textes ni null sur les routes `/api` (`ollama-compatibility.md`, section "Stop texts"), pour un modèle `.rkllm` un `format` (ou un `schema` dans `response_format`) qui n'est ni `"json"`, ni un objet, ni `""`, ni null, avec le message `invalid format: ...` (`ollama-compatibility.md`, section "Ask for JSON"), et une valeur incorrecte dans le Modelfile, aussi sur `/load_model` (`ollama-compatibility.md`, section "Wrong values in a Modelfile").
- **500 `Internal server error; details are in the rkllama server log`** : une erreur inattendue sur une route `/api` ou `/v1`, sur `/load_model` ou sur `/current_models`, par exemple `/api/show` pour un modèle dont le Modelfile n'est pas en UTF-8. La réponse est en JSON, et le journal du serveur contient les détails. Ollama envoie à la place le texte de l'erreur (`ollama-compatibility.md`, section "Errors on /v1"). `/rm`, `/unload_model`, `/unload_models` et `/models` répondent par une page HTML pour une telle erreur.
- **500 `Model '<name>' is not loaded (it may have been unloaded for another model). Try again.`** : une requête chat, generate ou embed d'un modèle `.rkllm`, ou une requête sur une route audio, dont le modèle a été déchargé après son chargement et avant sa tâche. C'est rare, par exemple un déchargement par l'API qui a atteint sa limite de temps.
- **500 `The vision encoder of model '<name>' gave <n> image tokens for <n> image(s), but N_IMAGE_TOKENS=<n> in the Modelfile needs <n>`** : une requête chat ou generate avec une image pour un modèle `.rkllm` dont `N_IMAGE_TOKENS` ne correspond pas à son encodeur de vision. Corrigez la ligne dans le Modelfile.
- **500 `Modelfile of model '<name>': <KEY> must be a whole number, not <value>`** : une requête chat ou generate avec une image pour un modèle `.rkllm` dont `IMAGE_WIDTH`, `IMAGE_HEIGHT` ou `N_IMAGE_TOKENS` est absent (`null`), vide ou n'est pas un nombre entier. Corrigez la ligne dans le Modelfile.
- **500 `The worker of model '<name>' failed the vision encoder task. Check the rkllama server log.`** : une requête chat ou generate avec une image pour un modèle `.rkllm` dont l'encodeur de vision a échoué, par exemple à cause d'un fichier `.rknn` endommagé, ou dont le worker s'est arrêté.
- **400 `<champ>: <raison>`**, par exemple `tools.0.function.name: Input should be a valid string` : une requête chat d'un modèle `.rkllm` avec un renderer (Qwen3.5), si un outil, un appel d'outil ou le `thinking` d'un message de l'assistant a un champ d'un mauvais type. Aussi `tools: the nesting is too deep` (imbrication trop profonde) et `tools: a number is NaN or too large` (nombre `NaN` ou trop grand), ou la même chose avec `tool_calls`. Détails dans `ollama-compatibility.md`, section "Prompt of Qwen3.5 (renderer)".
- **500 `The chat template of model '<name>' refused the request: ...`** : une requête chat ou generate d'un modèle `.rkllm` dont le template de chat refuse les messages ou le niveau de raisonnement, par exemple un chat sans message utilisateur, si le template en veut un. La fin du message est le texte du template. Si le template refuse seulement le rôle `system`, il n'y a pas d'erreur (`ollama-compatibility.md`, section "System prompt"). S'il refuse deux messages de suite avec le même rôle, rkllama les réunit et le lui demande encore une fois (`ollama-compatibility.md`, section "Neighbour messages of one role").
- **500 `The tokenizer of model '<name>' needs its own Python code, ...`** : requêtes chat et generate d'un modèle rkllm dont le tokenizer a son propre code et pas de `tokenizer.json`. Détails dans `ollama-compatibility.md`, section "Tokenizers with their own code".
- **500** avec un texte comme `EOF` : une requête chat avec `tools` d'un modèle `.rkllm` avec le parser de réponse `qwen3.5`, ou dont le template de chat contient `<function=`, par exemple Granite 4.2, si le modèle a écrit un appel d'outil fermé qui ne peut pas être analysé. Après le premier morceau d'un flux, c'est une ligne d'erreur. Sans `tools`, il n'y a pas d'erreur, et l'appel est du texte dans la réponse. Détails dans `ollama-compatibility.md`, section "Answer parsers".
- **500 `Failed to load the tokenizer of model '<name>'. Check its tokenizer/ folder and HUGGINGFACE_PATH in its Modelfile; details are in the rkllama server log`** : requêtes chat et generate d'un modèle rkllm dont le tokenizer n'a pas pu être téléchargé ou chargé, par exemple sans connexion internet à la première requête, ou avec un répertoire `tokenizer/` incomplet. Le journal du serveur contient la cause. Une requête d'embedding fonctionne quand même, mais sans contrôle de la longueur de l'entrée.
- **501** : une requête d'embedding pour un modèle `.gguf` lancé sans l'option embeddings ; détails dans `ollama-compatibility.md`, section "Generate and embed with .gguf models".
- **503** : des modèles avec des requêtes en cours occupent tous les emplacements de modèle, et aucun ne s'est libéré à temps (`/load_model`, et les routes chat, generate et embed). Ou le type de fichier d'un modèle chargé a changé, et ses requêtes en cours ne se sont pas terminées à temps (les routes chat, generate, embed et audio).
- **504** : le processus (worker) du modèle n'a pas répondu dans le délai `max_seconds_waiting_worker_response`, ou une requête à `/v1/images/generations` a attendu plus longtemps que ce délai une autre requête d'image (endpoints Ollama `/api/*` et OpenAI `/v1/*` ; en streaming seulement avant le début de la réponse, ou avant le premier morceau pour un modèle avec un parser de réponse, sinon le flux se termine par une ligne d'erreur). Envoyé avec l'en-tête `x-should-retry: false` ; détails dans `ollama-compatibility.md`, section "Worker timeouts".
- **Modèles `.gguf`** : une erreur HTTP de llama-server garde son statut, même quand la requête demande un flux. Le corps a la forme d'erreur de l'API que le client utilise. Si les arguments d'un appel d'outil ne sont pas un objet JSON, par exemple parce que la limite de tokens a coupé l'appel, `/api/chat` sans streaming répond **500** `llama-server returned invalid tool call arguments for "<name>"`. Un flux garde son statut 200 et se termine par une ligne d'erreur ; détails dans `ollama-compatibility.md`, section "Errors of llama-server (.gguf models)".
- Sur `/v1/*`, le corps d'erreur d'une requête de chat, de complétion ou d'embedding (modèles rkllm et `.gguf`), d'une requête de génération d'image, de synthèse vocale, de transcription ou de traduction (modèles RKNN) et de `/v1/models` et `/v1/models/<id>` est un objet d'erreur OpenAI (`message`, `type`, `param`, `code`) ; détails dans `ollama-compatibility.md`, section "Errors on /v1".

---

## **Conseils pratiques**
- **Validation des paramètres** : Vérifiez toujours les noms des modèles et les chemins des fichiers.  
- **Prompt système par défaut** : la ligne `SYSTEM="..."` du Modelfile d'un modèle `.rkllm` est le prompt système des requêtes de chat et de génération qui n'en ont pas. Détails dans `ollama-compatibility.md`, section "System prompt".  
- **Prompt brut** : `/api/generate` avec `"raw": true` envoie le prompt à un modèle `.rkllm` sans le template de chat. Détails : `ollama-compatibility.md`, section "Send a prompt without the chat template".  
- **Dépannage** : Consultez les journaux du serveur pour plus de détails sur les erreurs internes.
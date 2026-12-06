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
- **Obtenir le modèle chargé** : `GET /current_model`  
- **Générer une sortie** : `POST /generate`  
- **Télécharger un modèle depuis Hugging Face** : `POST /pull`  
- **Supprimer un modèle** : `POST /rm`

---

## **Endpoints de l'API**

### **1. GET /models**
#### **Description**
Retourne la liste des modèles disponibles dans le répertoire `~/RKLLAMA/models`.

#### **Requête**
```http
GET /models
```

#### **Réponse**
- **Code 200** : Liste des modèles disponibles.
  ```json
  {
    "models": [
      "model1.rkllm",
      "model2.rkllm",
      "model3.rkllm"
    ]
  }
  ```

- **Code 500** : Répertoire introuvable.
  ```json
  {
    "error": "Le dossier ~/RKLLAMA/models est introuvable."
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
  "model_name": "nom_du_modèle.rkllm"
}
```

#### **Réponse**
- **Code 200** : Modèle chargé avec succès.
  ```json
  {
    "message": "Modèle <model_name> chargé avec succès."
  }
  ```

- **Code 400** : Erreur liée à un modèle déjà chargé ou à des paramètres manquants.
  ```json
  {
    "error": "Un modèle est déjà chargé. Veuillez d'abord le décharger."
  }
  ```

- **Code 400** : Le nom n'est pas un nom de répertoire de modèle (vide, `.`, `..` ou contenant `/`).
  ```json
  {
    "error": "Invalid model name"
  }
  ```

- **Code 400** : Modèle introuvable.
  ```json
  {
    "error": "Modèle <model_name> introuvable dans le dossier /models."
  }
  ```

#### **Exemple**
```bash
curl -X POST http://localhost:8080/load_model \
-H "Content-Type: application/json" \
-d '{"model_name": "model1.rkllm"}'
```

---

### **3. POST /unload_model**
#### **Description**
Décharge le modèle actuellement chargé.

#### **Requête**
```http
POST /unload_model
```

#### **Réponse**
- **Code 200** : Succès.
  ```json
  {
    "message": "Modèle déchargé avec succès."
  }
  ```

- **Code 400** : Aucun modèle n'est chargé.
  ```json
  {
    "error": "Aucun modèle n'est actuellement chargé."
  }
  ```

#### **Exemple**
```bash
curl -X POST http://localhost:8080/unload_model
```

---

### **4. GET /current_model**
#### **Description**
Retourne le nom du modèle actuellement chargé.

#### **Requête**
```http
GET /current_model
```

#### **Réponse**
- **Code 200** : Succès.
  ```json
  {
    "model_name": "nom_du_modèle"
  }
  ```

- **Code 404** : Aucun modèle n'est chargé.
  ```json
  {
    "error": "Aucun modèle n'est actuellement chargé."
  }
  ```

#### **Exemple**
```bash
curl -X GET http://localhost:8080/current_model
```

---

### **5. POST /generate**
#### **Description**
Génère une réponse en utilisant le modèle chargé.

#### **Requête**
```http
POST /generate
Content-Type: application/json
```

##### **Paramètres**
```json
{
  "messages": "prompt ou chat_template",
  "stream": true
}
```

#### **Réponse**
- **Code 200** : Réponse générée.
  ```json
  {
    "id": "rkllm_chat",
    "object": "rkllm_chat",
    "created": null,
    "choices": [{
      "role": "assistant",
      "content": "sortie_rkllama",
      "finish_reason": "stop"
    }],
    "usage": {
      "prompt_tokens": null,
      "completion_tokens": null,
      "total_tokens": null
    }
  }
  ```

- **Code 400** : Aucun modèle n'est chargé.
  ```json
  {
    "error": "Aucun modèle n'est actuellement chargé."
  }
  ```

#### **Exemple**
```bash
curl -X POST http://localhost:8080/generate \
-H "Content-Type: application/json" \
-d '{"messages": "Bonjour, comment vas-tu ?", "stream": false}'
```

---

### **6. POST /pull**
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
  "model": "hf/nom_utilisateur/id_dépôt/fichier.rkllm"
}
```

#### **Réponse**
- **Code 200** : Téléchargement en cours.
```txt
Téléchargement <fichier> (<taille> MB)...
<progression>%
```

- **Code 400** : Erreur lors du téléchargement.
```txt
Erreur pendant le téléchargement : <erreur>
```

#### **Exemple**
```bash
curl -X POST http://localhost:8080/pull \
-H "Content-Type: application/json" \
-d '{"model": "hf/username/repo/file.rkllm"}'
```

---

### **7. DELETE /rm**
#### **Description**
Supprime un modèle spécifique.

#### **Requête**
```http
POST /rm
Content-Type: application/json
```

##### **Paramètres**
```json
{
  "model": "nom_du_modèle.rkllm"
}
```

#### **Réponse**
- **Code 200** : Succès.
  ```json
  {
    "message": "Le modèle a été supprimé avec succès."
  }
  ```

- **Code 400** : Le nom n'est pas un nom de répertoire de modèle (vide, `.`, `..` ou contenant `/`).
  ```json
  {
    "error": "Invalid model name"
  }
  ```

- **Code 404** : Modèle introuvable.
  ```json
  {
    "error": "Le modèle : {model} est introuvable."
  }
  ```

#### **Exemple**
```bash
curl -X DELETE http://localhost:8080/rm \
-H "Content-Type: application/json" \
-d '{"model": "model1.rkllm"}'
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
        "function": {
          "name": "obtenir_meteo_actuelle",
          "arguments": {
            "lieu": "Paris, FR",
            "format": "celsius"
          }
        }
      }
    ]
  },
  "done_reason": "tool_calls",
  "done": true
}
```

### **Compatibilité des Modèles**

| Type de Modèle | Format | Niveau de Support |
|-----------------|--------|-------------------|
| **Qwen 2.5+** | Balises `<tool_call></tool_call>` | ✅ Natif |
| **Qwen3.5** | `<tool_call>` avec XML `<function=...>` | ✅ Natif |
| **Llama 3.2+** | Détection JSON générique | ✅ Complet |
| **Autres LLMs** | Analyse JSON de fallback | ✅ Compatible |

### **Fonctionnalités**

- **Méthodes de détection multiples** pour différents formats de modèles
- **Support du streaming** - les appels d'outils fonctionnent en mode streaming et non-streaming
- **Normalisation des formats** - gère automatiquement `parameters` vs `arguments`
- **Analyse JSON robuste** avec méthodes de fallback
- **Appels d'outils multiples** dans une seule réponse
- **Prise en compte du raisonnement** - avec le raisonnement activé (thinking), les appels ne sont cherchés qu'après `</think>` ; un appel esquissé pendant le raisonnement n'est pas un appel

Pour la documentation complète, des exemples et le dépannage, voir le [Guide d'Appel d'Outils](./tools.md).

---

### **8. GET /**
#### **Description**
Affiche un message de bienvenue et un lien vers le projet GitHub.

#### **Réponse**
- **Code 200** :
  ```json
  {
    "message": "Bienvenue sur RK-LLama !",
    "github": "https://github.com/notpunhnox/rkllama"
  }
  ```

#### **Exemple**
```bash
curl -X GET http://localhost:8080/
```

---

## **Gestion des erreurs**
- **400** : Erreur liée à une mauvaise requête, par exemple un prompt plus long que le contexte du modèle, ou une entrée d'embedding plus longue que le contexte avec `"truncate": false` (détails dans `ollama-compatibility.md`, section "Embedding input longer than the context").  
- **400 `Invalid model name`** : sur toutes les routes qui prennent un nom de modèle (chat, generate, embed, `/api/show`, `/load_model`, `/rm`, create, delete, les routes audio et image, et `GET /files/<model>/images/<file>`), quand l'espace de noms ou le nom du modèle n'est pas un simple nom de répertoire : `.`, `..`, vide, ou plus d'un `/`, ou quand le nom du modèle contient un octet NUL (`\u0000`), dépasse 255 octets (comptés en UTF-8, donc `é` compte double) ou ne peut pas être encodé (un surrogate isolé comme `\ud800`). La requête est rejetée avant toute lecture, tout chargement ou toute écriture ; delete et `/rm` répondent donc 400, et non 404, pour un tel nom. `/pull` et `/api/pull` rejettent de la même façon un nom de modèle local invalide, mais sans HTTP 400 : ils répondent 200 avec la ligne `Error: Invalid model name` dans le flux texte et ne téléchargent rien.
- **400** sur `/api/create`, `/api/pull`, `/api/delete` et `/api/show` : `Request body must be a JSON object` pour un JSON invalide, un corps vide ou un JSON qui n'est pas un objet (`/api/show` ne remplace plus `'` par `"`, donc un corps entre apostrophes est un JSON invalide) ; `Missing model name` (create, delete et show) quand `model` est absent, null, vide ou n'est pas une chaîne. Ces trois routes prennent `model` et, à défaut, l'ancien champ `name` ; `model` l'emporte quand les deux sont envoyés. `/api/create` répond aussi 400 `Invalid Modelfile: missing FROM or HUGGINGFACE_PATH` quand `modelfile` est absent, null, n'est pas une chaîne, ou n'a pas de ligne `FROM=` ou pas de ligne `HUGGINGFACE_PATH=` ; rien n'est alors écrit.
- **404** : Ressource introuvable.  
- **404 `Model '<name>' not found`** : `/api/show` quand le répertoire du modèle n'existe pas (ou est un simple fichier).
- **404 `Image not found`** : `GET /files/<model>/images/<file>` quand le modèle n'a pas ce fichier image (fichier absent, répertoire, `.` ou `..`, ou nom contenant un octet NUL).
- **500** : Erreur interne au serveur.
- **504** : le processus (worker) du modèle n'a pas répondu dans le délai `max_seconds_waiting_worker_response` (endpoints Ollama `/api/*` et OpenAI `/v1/*` ; en streaming seulement si aucun token n'a encore été envoyé, sinon le flux se termine par une ligne d'erreur). Envoyé avec l'en-tête `x-should-retry: false` ; détails dans `ollama-compatibility.md`, section "Worker timeouts".
- Sur `/v1/*`, le corps d'erreur d'une requête de chat, de complétion ou d'embedding (modèles rkllm et `.gguf`) et de `/v1/models/<id>` est un objet d'erreur OpenAI (`message`, `type`, `param`, `code`) ; détails dans `ollama-compatibility.md`, section "Errors on /v1".

---

## **Conseils pratiques**
- **Validation des paramètres** : Vérifiez toujours les noms des modèles et les chemins des fichiers.  
- **Dépannage** : Consultez les journaux du serveur pour plus de détails sur les erreurs internes.
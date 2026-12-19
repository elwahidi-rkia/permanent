# Heomi — Plateforme Voix du Client (Version Cloud Permanente — 0 DH)

Version **permanente, rapide, 100 % gratuite (0 DH) et sans carte bancaire**, prête à mettre en ligne depuis ce dossier :

- **Frontend + Backend API :** **Vercel Hobby** (URL HTTPS permanente `*.vercel.app`, PC éteint, CDN mondial).
- **Base de données :** **Neon Serverless PostgreSQL** (1 Go gratuit, sans carte, ne se désactive jamais définitivement).
  - La table `comments` et vos **825 avis réels** (`data/avis_export.json`) sont **créés et importés automatiquement** au premier appel.
- **Analyse de sentiment ultra-rapide (< 5 ms) :**
  - Par défaut : **modèle léger distillé** depuis vos prédictions CamemBERT (`api/model_distilled.json`, 83 Ko) combiné à une détection de négation/indices français (zéro dépendance lourde, zéro quota).
  - *(Optionnel, gratuit sans carte)* : ajoutez une variable `GROQ_API_KEY` (créée sur https://console.groq.com) dans Vercel pour activer une analyse LLM ultra-rapide (`llama-3.1-8b-instant`).

---

## Déploiement permanent en 3 étapes (≈ 5 minutes)

### Étape 1 — Créer la base gratuite Neon (0 DH, sans carte)
1. Créez un compte gratuit sur **https://neon.tech** (avec GitHub ou email).
2. Cliquez sur **Create Project** (région `Europe / Frankfurt` par exemple).
3. Copiez la chaîne de connexion **`DATABASE_URL`** (`postgresql://...sslmode=require`).

### Étape 2 — Envoyer ce dossier sur GitHub
Dans un terminal (`cmd.exe` ou PowerShell) :
```bat
cd C:\Users\sanaa\heomi-cloud
git init
git add .
git commit -m "Heomi cloud permanent (Vercel + Neon)"
```
Créez un dépôt vide sur GitHub (ex. `heomi-voix-client-cloud`), puis :
```bat
git branch -M main
git remote add origin https://github.com/<votre-compte>/heomi-voix-client-cloud.git
git push -u origin main
```

### Étape 3 — Mettre en ligne sur Vercel (0 DH, sans carte)
1. Allez sur **https://vercel.com** et connectez-vous avec **GitHub**.
2. Cliquez sur **Add New → Project** puis sélectionnez **`heomi-voix-client-cloud`**.
3. Dans **Environment Variables**, ajoutez :
   - `DATABASE_URL` = *(votre lien Neon de l'étape 1)*
   - `DASHBOARD_ADMIN_USER` = *(votre identifiant Direction)*
   - `DASHBOARD_ADMIN_PASSWORD` = *(votre mot de passe Direction fort)*
   - *(Optionnel)* `GROQ_API_KEY` = *(votre clé gratuite `gsk_...` depuis console.groq.com)*
4. Cliquez sur **Deploy**.

En moins d'une minute, vous obtenez une **URL HTTPS permanente** du type `https://heomi-voix-client-cloud.vercel.app` qui marche **24h/24, PC éteint**, avec les **825 avis déjà chargés** !

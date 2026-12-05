# Deploying AcciRisk on Oracle Cloud Always Free (Ubuntu VM)

**AcciRisk — Road Accident Severity Prediction and Risk Factor Analysis**  
*Predict Severity. Assess Risk. Prioritize Safety.*

---

## 0. Oracle Cloud Network & Ubuntu Firewall Setup
1. In the **Oracle Cloud Console → Networking → Virtual Cloud Networks → Security List**, add Ingress Rules for:
   - TCP port `22` (SSH)
   - TCP port `80` (HTTP, needed for Let's Encrypt)
   - TCP port `443` (HTTPS)
2. Point a free domain/subdomain (e.g., **DuckDNS** or your own domain) `A` record to your VM's **Public IPv4 address** so Certbot can issue a trusted HTTPS certificate.
3. On the Ubuntu VM (Oracle Ubuntu images use `iptables` by default), allow ports `80` and `443`:
   ```bash
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
   sudo netfilter-persistent save
   ```

---

## 1. Install System Packages (Python 3.15, MySQL, Nginx, Certbot)
The saved ML model (`models/saferoute_best_model.joblib`) was built with **Python 3.15** and **scikit-learn 1.9.1**.
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y software-properties-common git mysql-server nginx certbot python3-certbot-nginx
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.15 python3.15-venv python3.15-dev
```

---

## 2. Clone Project & Install Pinned Python Dependencies
```bash
sudo mkdir -p /opt/accirisk
sudo chown ubuntu:ubuntu /opt/accirisk
git clone <YOUR_GITHUB_REPO_URL> /opt/accirisk
cd /opt/accirisk

python3.15 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
*(If your Git repository stores this folder under `fresh1/`, set `WorkingDirectory=/opt/accirisk/fresh1` in `deploy/accirisk.service` and adjust paths accordingly.)*

---

## 3. Configure MySQL & Restricted App Account
```bash
sudo systemctl enable --now mysql

# Create schema (4 tables in database `saferoute_simple`)
sudo mysql < /opt/accirisk/database.sql

# Edit password placeholder first, then create the restricted `saferoute_app` user
nano /opt/accirisk/deploy/setup_db_user.sql
sudo mysql < /opt/accirisk/deploy/setup_db_user.sql
```

Create `/opt/accirisk/.env` from `.env.example` and fill in your real values:
```bash
cp /opt/accirisk/.env.example /opt/accirisk/.env
nano /opt/accirisk/.env
chmod 600 /opt/accirisk/.env
```

---

## 4. Upload the 500k CSV via SCP & Run One-Time Import
Run this from your **Windows PowerShell** laptop (replace `<VM_PUBLIC_IP>` and `<SSH_KEY>`):
```powershell
scp -i <SSH_KEY> C:\Users\Isha\Desktop\f11\fresh1\dataset\US_Accidents_March23_sampled_500k.csv ubuntu@<VM_PUBLIC_IP>:/opt/accirisk/dataset/
```

Back on the **Ubuntu VM**, import the 500,000 rows using a temporary admin env override (because `saferoute_app` only has `SELECT` on `accidents`):
```bash
cd /opt/accirisk
source venv/bin/activate
IMPORT_DB_USER=root IMPORT_DB_PASSWORD='<YOUR_MYSQL_ROOT_PASSWORD>' python import_accidents.py
```

---

## 5. Enable systemd Service (24/7 Auto-Restart)
```bash
sudo cp /opt/accirisk/deploy/accirisk.service /etc/systemd/system/accirisk.service
sudo systemctl daemon-reload
sudo systemctl enable --now accirisk
sudo systemctl status accirisk
```

Verify locally on the VM:
```bash
curl http://127.0.0.1:8000/api/health
```

---

## 6. Enable Nginx Reverse Proxy & Public HTTPS
```bash
# Replace accirisk.example.com with your domain in nginx_accirisk.conf first
nano /opt/accirisk/deploy/nginx_accirisk.conf
sudo cp /opt/accirisk/deploy/nginx_accirisk.conf /etc/nginx/sites-available/accirisk
sudo ln -sf /etc/nginx/sites-available/accirisk /etc/nginx/sites-enabled/accirisk
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl reload nginx

# Obtain and configure free Let's Encrypt HTTPS certificate
sudo certbot --nginx -d accirisk.example.com
```

Verify your public HTTPS deployment:
```bash
curl https://accirisk.example.com/api/health
```

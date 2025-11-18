# 🚀 Deployment Guide - Hugging Face Spaces

Complete guide to deploy the Brazilian Pasture Synthetic Image Generator to Hugging Face Spaces.

---

## 📋 Prerequisites

Before deploying, ensure you have:

- ✅ **Hugging Face Account** - [Sign up here](https://huggingface.co/join)
- ✅ **HF Token** - [Create token](https://huggingface.co/settings/tokens) with **write** permissions
- ✅ **SD 3.5 Medium Access** - [Accept license](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)
- ✅ **Git installed** - For pushing code

---

## 🧪 Step 1: Test Locally (RECOMMENDED)

Before deploying, test the app in Google Colab:

1. **Open test notebook:**
   ```
   https://colab.research.google.com/github/Kiwiabacaxi/img-sinth/blob/main/notebooks/apps/Colab_Gradio_App_Test.ipynb
   ```

2. **Run all cells** and verify:
   - ✅ App launches without errors
   - ✅ Interface looks correct
   - ✅ Can generate images successfully
   - ✅ Metadata is correct

3. **Note any issues** and fix before deploying

---

## 🏗️ Step 2: Create Hugging Face Space

### Option A: Via Web Interface (Easiest)

1. **Go to:** https://huggingface.co/new-space

2. **Configure Space:**
   - **Owner:** Your username
   - **Space name:** `grass-image-generator` (or your choice)
   - **License:** MIT
   - **Select SDK:** Gradio
   - **Space hardware:** CPU (upgrade later if needed)
   - **Visibility:** Public

3. **Click "Create Space"**

### Option B: Via Git Clone (Advanced)

```bash
# Clone the empty Space
git clone https://huggingface.co/spaces/YOUR_USERNAME/grass-image-generator
cd grass-image-generator

# Copy app files
cp /path/to/img-sinth/apps/gradio-space/* .

# Commit and push
git add .
git commit -m "Initial deployment"
git push
```

---

## 📦 Step 3: Upload App Files

Upload these files to your Space (via web UI or git push):

**Required files:**
```
grass-image-generator/
├── app.py                  # Main Gradio app
├── core_pipeline.py        # Generation pipeline
├── prompt_manager.py       # Prompt management
├── requirements.txt        # Dependencies
└── README.md               # Space documentation
```

**Upload via Web UI:**
1. Click "Files and versions" tab
2. Click "Add file" → "Upload files"
3. Drag and drop all 5 files
4. Commit message: "Initial deployment"
5. Click "Commit changes to main"

**Upload via Git:**
```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/grass-image-generator
cd grass-image-generator
cp /path/to/img-sinth/apps/gradio-space/*.py .
cp /path/to/img-sinth/apps/gradio-space/*.txt .
cp /path/to/img-sinth/apps/gradio-space/*.md .
git add .
git commit -m "Deploy Gradio app"
git push
```

---

## 🔑 Step 4: Configure Secrets

The app needs your HF token to download SD 3.5 Medium.

1. **Go to Space Settings:**
   - Your Space → Settings (gear icon)

2. **Add Secret:**
   - Click "New secret"
   - Name: `HF_TOKEN`
   - Value: Your Hugging Face token
   - Click "Save"

3. **Verify:**
   - Secret should appear as `HF_TOKEN` (hidden value)

---

## ⚙️ Step 5: Configure Space Settings

### Space Hardware (Important!)

**Free Tier (CPU):**
- ✅ No cost
- ❌ VERY slow (5-10 min per image)
- Use for: Testing only

**Zero GPU (T4 on-demand):**
- ✅ No cost
- ✅ Fast generation (~30-60 sec)
- ⚠️ May queue if busy
- Use for: Public demo

**Upgraded (T4 dedicated):**
- 💰 ~$60/month
- ✅ Always available
- ✅ Fast and reliable
- Use for: Production

**To upgrade:**
1. Settings → Space hardware
2. Select: Zero GPU (T4) or Upgraded
3. Follow payment instructions if needed

### Recommended Settings:

```yaml
# Space Settings
SDK: gradio
SDK version: 4.0.0
Python version: 3.10
Storage: Persistent (if saving files)

# Hardware
Start with: Zero GPU (T4)
Upgrade to: Upgraded T4 if popular
```

---

## 🧪 Step 6: Test Deployed Space

1. **Wait for build** (~3-5 minutes)
   - Watch "Building" indicator
   - Check logs for errors

2. **Open your Space:**
   - URL: `https://huggingface.co/spaces/YOUR_USERNAME/grass-image-generator`

3. **Test generation:**
   - Select: Brachiaria brizantha → Saúde Ótima
   - Click "Generate Images"
   - First generation: ~2-3 minutes (model download)
   - Subsequent: ~30-60 seconds

4. **Verify:**
   - ✅ Images generate correctly
   - ✅ Metadata is accurate
   - ✅ Prompt preview works
   - ✅ No errors in logs

---

## 📊 Step 7: Monitor Usage

### View Logs:

1. Space page → "Logs" tab
2. Check for:
   - Model loading success
   - Generation requests
   - Errors or warnings

### Analytics:

1. Settings → Analytics
2. Track:
   - Number of users
   - Generation count
   - Uptime

---

## 🎨 Step 8: Customize (Optional)

### Update README.md Header:

Edit the YAML frontmatter in README.md:

```yaml
---
title: Your Custom Title
emoji: 🌱  # Change emoji
colorFrom: green  # Customize colors
colorTo: blue
pinned: true  # Pin to your profile
---
```

### Add Examples:

Edit `app.py` to add custom examples:

```python
gr.Examples(
    examples=[
        ["Species", "Condition", 1, 5.5, 30, True, 42],
        # Add more examples...
    ],
    ...
)
```

### Custom Domain (Pro):

If you have Hugging Face Pro:
1. Settings → Custom domain
2. Add your domain (e.g., grass-gen.yourdomain.com)

---

## 🐛 Troubleshooting

### Build Fails:

**Error:** `Could not find a version that satisfies the requirement...`
- **Fix:** Update version in `requirements.txt`

**Error:** `Permission denied`
- **Fix:** Check HF_TOKEN has write permissions

### Runtime Errors:

**Error:** `Failed to load SD 3.5 Medium`
- **Fix:** Verify HF_TOKEN is set in Secrets
- **Fix:** Accept license at SD 3.5 Medium model page
- **Note:** App will fallback to SDXL automatically

**Error:** `CUDA out of memory`
- **Fix:** Upgrade to T4 GPU (Zero GPU or Upgraded)
- **Fix:** Reduce batch size in app settings

**App is slow:**
- **Fix:** Upgrade from CPU to Zero GPU
- **Note:** First generation is always slow (model download)

### App Won't Start:

1. **Check logs** for specific error
2. **Verify all files** are uploaded
3. **Check requirements.txt** has correct versions
4. **Restart Space:** Settings → "Factory reboot"

---

## 🔄 Updating the App

### Via Web UI:

1. Files and versions → Click file to edit
2. Make changes
3. Commit with description
4. Space will rebuild automatically

### Via Git:

```bash
cd grass-image-generator
# Make changes to files
git add .
git commit -m "Update: description of changes"
git push
```

---

## 💰 Cost Optimization

### Free Tier Strategy:

1. **Start with Zero GPU (T4)**
   - Free
   - Queue when busy
   - Good for demo

2. **Monitor usage**
   - Check analytics daily
   - Note peak times

3. **Upgrade if needed**
   - > 100 users/day → Consider Upgraded T4
   - High wait times → Upgrade

### Cost Breakdown:

| Hardware | Cost/month | Speed | Recommendation |
|----------|------------|-------|----------------|
| CPU | $0 | Very slow | Testing only |
| Zero GPU (T4) | $0 | Fast | **START HERE** |
| Upgraded (T4) | ~$60 | Fast | If popular |
| Upgraded (A10G) | ~$600 | Fastest | Not needed |

**Recommendation:** Use Zero GPU until you have consistent high traffic.

---

## 🌐 Sharing Your Space

### Direct Link:
```
https://huggingface.co/spaces/YOUR_USERNAME/grass-image-generator
```

### Embed in Website:

```html
<iframe
  src="https://YOUR_USERNAME-grass-image-generator.hf.space"
  frameborder="0"
  width="850"
  height="450"
></iframe>
```

### Share on Social Media:

- Twitter: "Check out my AI-powered pasture image generator! 🌱"
- LinkedIn: Professional post about the tool
- Reddit: r/MachineLearning, r/computervision

---

## 📈 Next Steps

After successful deployment:

1. **Add to your portfolio** - Link in README, website
2. **Write blog post** - Medium, Dev.to about the project
3. **Submit to showcases** - HF Spaces showcase, Made with ML
4. **Gather feedback** - Add feedback form in app
5. **Iterate** - Improve based on user feedback

---

## 📚 Resources

- **HF Spaces Docs:** https://huggingface.co/docs/hub/spaces
- **Gradio Docs:** https://gradio.app/docs
- **Project Repo:** https://github.com/Kiwiabacaxi/img-sinth
- **Roadmap:** See `docs/roadmap.md`

---

## 🎉 Success!

If you've reached this point, congratulations! 🎊

Your app is now:
- ✅ Live and accessible worldwide
- ✅ Generating images 24/7
- ✅ Scalable and maintainable
- ✅ Free (or very low cost)

**Share your Space URL and start getting users!**

---

**Need help?** Open an issue: https://github.com/Kiwiabacaxi/img-sinth/issues

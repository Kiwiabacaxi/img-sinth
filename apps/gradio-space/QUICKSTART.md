# ⚡ Quick Start - Gradio App

Get the app running in 5 minutes!

---

## 🚀 Test in Colab (Fastest)

1. **Open notebook:**
   ```
   https://colab.research.google.com/github/Kiwiabacaxi/img-sinth/blob/main/notebooks/apps/Colab_Gradio_App_Test.ipynb
   ```

2. **Run all cells** (Runtime → Run all)

3. **Get public link** and start generating!

**That's it!** ✨

---

## 🌐 Deploy to HF Spaces (5 steps)

1. **Create Space:**
   - Go to: https://huggingface.co/new-space
   - Name: `grass-image-generator`
   - SDK: Gradio

2. **Upload files:**
   - `app.py`
   - `core_pipeline.py`
   - `prompt_manager.py`
   - `requirements.txt`
   - `README.md`

3. **Add HF_TOKEN secret:**
   - Settings → New secret
   - Name: `HF_TOKEN`
   - Value: Your HF token

4. **Upgrade to Zero GPU:**
   - Settings → Space hardware
   - Select: Zero GPU (T4)

5. **Test it!**
   - Generate an image
   - Share the link

**Done!** 🎉

---

## 📖 Full Documentation

- **Deploy Guide:** See `DEPLOY.md`
- **Project Roadmap:** See `../../docs/roadmap.md`
- **Main README:** See `README.md`

---

## 🐛 Quick Troubleshooting

**App won't start:**
- Check logs for errors
- Verify all files uploaded
- Restart Space

**Slow generation:**
- Upgrade to GPU (not CPU)
- First generation always slow

**Model load fails:**
- Set HF_TOKEN in secrets
- Accept SD 3.5 Medium license

---

**Need help?** See full guide in `DEPLOY.md`

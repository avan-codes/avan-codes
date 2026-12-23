<img src="https://raw.githubusercontent.com/avan-codes/avan-codes/main/readme_image_1.png" alt="Pranjal Saini, AI/ML engineer" width="100%" />
 
# Pranjal Saini
 
AI/ML engineer from Barabanki, India. I build language models and retrieval systems in PyTorch.
 
<div align="center">
 
<a href="https://www.linkedin.com/in/pranjal-saini/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" /></a>
&nbsp;
<a href="https://instagram.com/code_ninja_offsec/"><img src="https://img.shields.io/badge/Instagram-180707?style=for-the-badge&logo=instagram&logoColor=EF4444&labelColor=180707" alt="Instagram" /></a>
&nbsp;
<a href="https://x.com/advait_pranjal"><img src="https://img.shields.io/badge/X-180707?style=for-the-badge&logo=x&logoColor=white" alt="X" /></a>
&nbsp;
<a href="mailto:pranjalsaini05858@gmail.com"><img src="https://img.shields.io/badge/Email-180707?style=for-the-badge&logo=gmail&logoColor=EF4444&labelColor=180707" alt="Email" /></a>
&nbsp;
<a href="https://pranjal-saini.vercel.app"><img src="https://img.shields.io/badge/Portfolio-180707?style=for-the-badge&logo=vercel&logoColor=white" alt="Portfolio" /></a>
&nbsp;
<a href="https://huggingface.co/pranjalsaini"><img src="https://img.shields.io/badge/HuggingFace-180707?style=for-the-badge&logo=huggingface&logoColor=FFD21E" alt="Hugging Face" /></a>
 
</div>
 
## My story
 
I'm studying for a diploma in computer science at Government Polytechnic Unnao, and I'll finish in June 2027.
 
My first ML internship was at Code Virus Security in 2025. The job was catching threats: I wrote Python pipelines for the logs, trained detection models and served their predictions through an API.
 
A year later, at Xane AI, I went a level deeper and built a 21M-parameter GPT from scratch: attention layers, training pipeline, then instruction tuning on automotive data.
 
Now I'm a research intern at my college, working on kidney stone detection from CT scans. A fine-tuned VGG16 did far better than the CNN I designed myself, and I'm writing up the comparison.
 
I like building the whole path: data, model, evaluation, and an API that someone can call.
 
## GitHub stats
 
<div align="center">
 
<img width="49%" src="https://github-stats-extended.vercel.app/api?username=avan-codes&show_icons=true&count_private=true&include_all_commits=true&hide_rank=true&hide_border=true&title_color=EF4444&icon_color=DC2626&text_color=FCA5A5&bg_color=180707&card_width=500" alt="GitHub stats" />
<img width="49%" src="https://github-stats-extended.vercel.app/api/top-langs/?username=avan-codes&layout=compact&langs_count=8&hide_border=true&title_color=EF4444&text_color=FCA5A5&bg_color=180707&card_width=500" alt="Top languages" />
 
<br/>
 
<img width="100%" src="https://streak-stats.demolab.com/?user=avan-codes&hide_border=true&background=180707&stroke=EF4444&ring=DC2626&fire=EF4444&currStreakLabel=EF4444&sideLabels=FCA5A5&currStreakNum=FCA5A5&sideNums=FCA5A5&dates=DC2626&titleColor=EF4444&card_width=1180" alt="GitHub streak" />
 
</div>
 
## Contribution snake
 
<div align="center">
 
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/avan-codes/avan-codes/output/github-snake-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/avan-codes/avan-codes/output/github-snake.svg" />
  <img alt="Snake eating my contributions" src="https://raw.githubusercontent.com/avan-codes/avan-codes/output/github-snake.svg" />
</picture>
 
</div>
 
## Projects
 
### SQLGPT: plain English to SQL
 
GPT models in three sizes, built from scratch in PyTorch and trained on WikiSQL (80K+ pairs). SQLGPT-10M scores **36% exact match and 0.86 BLEU** on a 200-example test subset. Includes instruction tuning, beam search, a read-only SQLite evaluator and 36 tests.
 
[Code](https://github.com/avan-codes/SQLGPT) · Models: [10M](https://huggingface.co/pranjalsaini/SQLGPT-10M), [15M](https://huggingface.co/pranjalsaini/SQLGPT-15M), [30M](https://huggingface.co/pranjalsaini/SQLGPT-30M)
 
### Mind-R3: psychology answers with sources
 
A retrieval (RAG) app over about 100 psychology books (~242K vectors), built with FastAPI, React, FAISS and LangChain. Every answer cites its sources. An LLM judge rated faithfulness **4.67/5**.
 
[Code](https://github.com/avan-codes/mind-r3)
 
### Kidney stone detection from CT scans
 
Stone vs. non-stone classification, with a training-to-inference pipeline and a FastAPI endpoint. Manuscript in preparation.
 
| Model | Accuracy | Precision | F1 |
|---|---|---|---|
| **VGG16** | **82.3%** | **85.4%** | **82.3%** |
| GoogLeNet | 79.2% | 79.5% | 79.2% |
| ResNet50 | 74.0% | 77.9% | 73.4% |
| Custom CNN | 58.3% | 55.1% | 46.4% |
 
[Code](https://github.com/avan-codes/Kidney-Disease-Classification-Research) · Models: [VGG16](https://huggingface.co/pranjalsaini/kidney-disease-vgg16), [ResNet50](https://huggingface.co/pranjalsaini/kidney-disease-resnet50), [GoogLeNet](https://huggingface.co/pranjalsaini/kidney-disease-googlenet), [Custom CNN](https://huggingface.co/pranjalsaini/kidney-disease-custom-cnn)
 
### Also built
 
- **Stock Sight:** Apple stock forecasting with an LSTM, walk-forward evaluation and backtesting. [Code](https://github.com/avan-codes/Stock-Price-Prediction-Apple) · [Demo](https://stock-sight-main.vercel.app/)
- **WineSynth:** wine quality prediction with a Random Forest on the Red Wine dataset. [Code](https://github.com/avan-codes/WineSynth)
 
## Tools
 
- **Models:** PyTorch, TensorFlow, Scikit-learn, Hugging Face Transformers, LoRA/QLoRA
- **Retrieval:** LangChain, FAISS, ChromaDB
- **Apps:** Python, JavaScript, FastAPI, React, Tailwind CSS, Docker
 
## Hackathons and courses
 
- Finalist, TNX-CODATHON 2K26 (top 40 of 538 teams), one of 10+ hackathons I've entered
- Appreciation at RIFT '26 Hackathon and EY Techathon
- Letter of recommendation from eDC, IIT Delhi
- Fundamentals of Deep Learning (NPTEL, IISc), Deep Learning (Scaler), Geo Data Processing Using AI/ML (ISRO)
 

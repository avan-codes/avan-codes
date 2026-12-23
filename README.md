<img src="https://raw.githubusercontent.com/avan-codes/avan-codes/main/readme_image_1.png" alt="Pranjal Saini, AI/ML engineer" width="100%" />
 
# Pranjal Saini
 
AI/ML engineer from Barabanki, India. I build language models and retrieval systems in PyTorch.
 
[Portfolio](https://pranjal-saini.vercel.app) · [LinkedIn](https://www.linkedin.com/in/pranjal-saini/) · [Hugging Face](https://huggingface.co/pranjalsaini) · [X](https://x.com/advait_pranjal) · [Instagram](https://instagram.com/code_ninja_offsec/) · [Email](mailto:pranjalsaini05858@gmail.com)
 
## My story
 
I'm studying for a diploma in computer science at Government Polytechnic Unnao, and I'll finish in June 2027.
 
My first ML internship was at Code Virus Security in 2025. The job was catching threats: I wrote Python pipelines for the logs, trained detection models and served their predictions through an API.
 
A year later, at Xane AI, I went a level deeper and built a 21M-parameter GPT from scratch: attention layers, training pipeline, then instruction tuning on automotive data.
 
Now I'm a research intern at my college, working on kidney stone detection from CT scans. A fine-tuned VGG16 did far better than the CNN I designed myself, and I'm writing up the comparison.
 
I like building the whole path: data, model, evaluation, and an API that someone can call.
 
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
 

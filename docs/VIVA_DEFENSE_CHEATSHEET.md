# Viva Voce & Thesis Defense Preparation Guide
## Cyberbullying Prediction Using Machine Learning

This cheatsheet provides 25 anticipated questions that university examiners, professors, and technical reviewers commonly ask during final-year engineering and master's project defenses, along with precise, high-scoring technical answers.

---

### Q1: What is the primary difference between Cyberbullying and Cyberaggression?
**Answer:**  
Cyberaggression refers to one-off hostile, offensive, or profane communication that does not necessarily involve systematic repetition or a power imbalance. Cyberbullying is a severe subset of aggression characterized by:
1. Intentional harm,
2. Repetitive patterns,
3. Power asymmetry between perpetrator and victim,
4. Social reinforcement or escalation by bystanders.  
In CYBY24, Class 2 is *Aggression (not bullying)*, whereas Classes 3 and 4 represent *Bullying with Low and High Aggression*.

---

### Q2: Why is standalone tweet classification inadequate for cyberbullying detection?
**Answer:**  
Standalone tweets often use ambiguous slang, profanity, or sarcasm that cannot be disambiguated in isolation. For example, gaming discussions frequently contain terms like *"trash"* or *"you're dead"*, which are benign in context. Conversely, subtle harassment often uses superficially polite words. Observing the entire conversational thread—specifically how bystanders react—is essential to discern whether the target is being defended or piled on.

---

### Q3: What is the "Change of Mind" (CoM) rate, and why is it 60.4% in the CYBY24 study?
**Answer:**  
The Change of Mind (CoM) rate measures the percentage of instances where human experts changed their classification label when given access to the conversation thread (Round 2) compared to seeing the post in isolation (Round 1). The 60.4% rate reveals that over 6 out of 10 posts are misjudged when examined out of context, with 47.1% of shifts transitioning from *Normal* to *Bullying* or *Aggression* due to toxic bystander contagion.

---

### Q4: What are the four bystander roles defined in the IEEE Access 2026 paper?
**Answer:**  
1. **Instigator:** Escalates and reinforces the bullying (e.g., cheering insults, adding new attacks).
2. **Defender:** Intervenes prosocially to support the victim, refute falsehoods, or de-escalate hostility.
3. **Impartial:** Objective bystander providing neutral commentary or factual observations without taking sides.
4. **Other:** Off-topic chatter, automated bots, spam, or irrelevant replies.

---

### Q5: What is the purpose of the Maximum Softmax Probability (MSP) Filter Layer?
**Answer:**  
In a two-stage sequential pipeline, errors in Stage 1 (role classification) can cascade and degrade Stage 2 (severity classification). The filter layer uses the Maximum Softmax Probability:

$$\text{MSP}(x_i) = \max_{c} (\text{Softmax}(z_{i,c}))$$

It establishes a confidence threshold $\tau$ corresponding to a permissible error rate (e.g., 5%, 10%, 15%). Only predictions meeting or exceeding $\tau$ are propagated as confident context, while uncertain predictions are filtered out, boosting overall F1 from 0.80 to 0.91+.

---

### Q6: What was the major weakness in the published IEEE 2026 paper's results, and how did your project solve it?
**Answer:**  
In Table 20 of the published paper, the minority class **"Bullying with High Aggression"** suffered an alarming **38.9% error rate** (only 72 out of 118 correctly classified) due to extreme class imbalance (representing only 4.2% of dataset threads).  
**Our Solution:** In SAB-Net, we introduced **Class-Balanced Focal Re-Weighting** ($w_c = \frac{N}{k \cdot N_c}$) and explicit conversational dynamic features (Toxicity Contagion Index and Defender-to-Instigator ratios). This penalizes false negatives on the minority class and significantly restores sensitivity on severe threats.

---

### Q7: Why did Zero-Shot LLMs (BART, BERT, GPT-Neo) perform so poorly (F1 0.13 - 0.39) compared to your model?
**Answer:**  
As documented in Table 15 of the paper:
1. LLMs pre-trained on generic text lack domain-specific calibration for fine-grained thread dynamics.
2. Fine-grained cyberbullying involves subtle distinctions between *Aggression* and *Bullying with Low Aggression* that generic zero-shot prompts cannot resolve without task-specific tuning.
3. Zero-shot inference lacks intermediate bystander role representations and MSP confidence filtering.

---

### Q8: How did you ensure there is no data leakage between your training and testing sets?
**Answer:**  
We utilized **GroupShuffleSplit** grouped strictly on `thread_id`. Because a single thread consists of a main tweet and multiple bystander replies, standard random splitting would scatter replies from the same thread across both train and test sets, artificially inflating test scores. Group splitting guarantees that the model is evaluated on completely unseen conversation sessions.

---

### Q9: Why did the IEEE paper authors warn against using Reply-IDs as features?
**Answer:**  
Table 19 in the paper showed that models trained with numeric reply IDs suffered from **overfitting via identifier memorization**. Instead of learning generalizable semantic and interaction cues, the neural network simply memorized which ID numbers belonged to controversial threads. SAB-Net strips out raw IDs and instead extracts structural ratios (reply count, instigator ratios, contagion velocity).

---

### Q10: How does your system compute the Toxicity Contagion Index?
**Answer:**  
$$\text{Contagion Index} = \frac{N_{\text{instigators}}}{\max(N_{\text{replies}}, 1)}$$
A high index indicates that the conversation has devolved into a hostile mobbing event, which heavily tips the Stage 2 classifier toward *Bullying with High Aggression*.

---

### Q11: What is the Defender-to-Instigator ratio, and how does it influence classification?
**Answer:**  
$$\text{Ratio} = \frac{N_{\text{defenders}} + 1}{N_{\text{instigators}} + 1}$$
When this ratio is high (>2.0), the thread is being actively moderated by peer defenders, signaling de-escalation and mitigating severity. When the ratio is <0.5, instigators dominate, indicating severe cyberbullying.

---

### Q12: What metrics did you use for evaluation and why?
**Answer:**  
Because the CYBY24 dataset is inherently imbalanced (Aggression represents 50.1% while High Bullying represents only 4.2%), standard accuracy is misleading (a naive model predicting only majority classes could score ~50% accuracy with zero utility). Therefore, we report:
- **Weighted Precision, Recall, and F1-Score**
- **Macro F1-Score** (treating all classes equally)
- **Per-class Precision, Recall, and Confusion Matrices**

---

### Q13: How does your web application handle real-time inference?
**Answer:**  
The Flask application exposes a dual-mode engine:
1. An asynchronous pipeline that parses incoming threads and replies.
2. Stage 1 classifies each bystander reply in sub-10ms latency and checks the MSP threshold.
3. Stage 2 extracts dynamic conversational vectors and computes final severity probabilities.
4. The frontend visualizes the results with live probability bars, moderation guidelines, and CoM shift badges.

---

### Q14: What is the function of the Change of Mind (CoM) Simulator?
**Answer:**  
The simulator lets platform moderators and researchers interactively adjust bystander dynamics (e.g. dragging a slider to add 3 defenders or 3 instigators to the same base tweet) and see in real time how the prediction transitions between *Aggression* and *Bullying*. It demonstrates the empirical validity of the paper's findings.

---

### Q15: What moderation actions are mapped to the four severity classes?
**Answer:**  
- **Normal:** *Safe* (Content complies with platform policies).
- **Aggression:** *Monitor Discussion* (Heated debate or profanity without targeted personal harassment).
- **Bullying with Low Aggression:** *Issue Warning / Restrict Thread* (Targeted patronizing remarks or hostile bystander pile-on detected).
- **Bullying with High Aggression:** *Immediate Intervention / Account Review* (Severe targeted threats, dehumanization, or toxic contagion identified).

---

### Q16: Why are single-sentence hate speech benchmarks insufficient compared to CYBY24?
**Answer:**  
Single-sentence benchmarks (such as HateXplain, OffensEval, or Davidson) evaluate tweets in total isolation without conversation context. In social media, however, 60.4% of bullying classifications shift when thread context is revealed (the Change of Mind phenomenon). Isolated posts miss sarcasm, banter between friends, and bystander reinforcement (instigation) that turns an ordinary argument into a cyberbullying episode.

---

### Q17: What was the inter-annotator agreement in the CYBY24 dataset?
**Answer:**  
Three PhD experts in psychology, organizational behavior, and social bullying annotated the corpus. The inter-annotator agreement was evaluated using **Fleiss' Kappa**:
- $\kappa = 0.88$ for bystander role labeling (Substantial agreement)
- $\kappa = 0.92$ for fine-grained cyberbullying severity (Near-perfect agreement)

---

### Q18: What is the mathematical formulation of the Softmax function in Stage 1?
**Answer:**  
$$P(y = c \mid x_i) = \frac{e^{z_c}}{\sum_{j=1}^{C} e^{z_j}}$$
Where $z_c$ is the logit for class $c \in \{\text{Instigator, Defender, Impartial, Other}\}$.

---

### Q19: Why use a Step-Wise sequential pipeline instead of an end-to-end multi-task model?
**Answer:**  
As demonstrated in Section V-C1 of the IEEE paper, bystander roles are not merely parallel outputs; they are **causative, intermediate features** that directly determine whether a post escalates into cyberbullying. The sequential step-wise architecture explicitly captures this dependency and allows the MSP filter layer to discard unreliable role predictions before they contaminate thread severity estimation.

---

### Q20: What are the ethical considerations in deploying automated cyberbullying detection?
**Answer:**  
1. **False Positives:** Automated account suspensions could stifle legitimate free expression or friendly banter.
2. **Cultural Slang Nuance:** Slang terms like *"trash"* vary across communities and gaming cultures.
3. **Privacy:** Thread-level analysis requires inspecting public conversation replies, which must adhere to GDPR and data protection standards.
4. **Human-in-the-loop:** The system is designed as an assistive intelligence dashboard providing confidence scores and actionable recommendations to human moderators rather than fully autonomous censorship.

---

### Q21: How many tokens can your text preprocessing pipeline handle?
**Answer:**  
In accordance with Table 9 of the IEEE paper, inputs are tokenized up to 256 tokens per post, covering over 99% of microblog tweet lengths on social media platforms.

---

### Q22: What happens when an input has no bystander replies?
**Answer:**  
SAB-Net automatically detects that $N_{\text{replies}} = 0$, defaults the conversational dynamic vector to baseline, and performs classification based on the standalone post representation while clearly notifying the user that thread evidence is absent.

---

### Q23: What programming languages, frameworks, and libraries were used?
**Answer:**  
- **Backend & ML:** Python 3, PyTorch, Hugging Face Transformers, Scikit-Learn, Pandas, NumPy, Joblib, SciPy.
- **NLP & Lexical:** NLTK, WordNet.
- **Web Application:** Flask, Jinja2, Vanilla CSS (Modern Dark Glassmorphism), Vanilla JavaScript.
- **Desktop Application:** Tkinter, ttk (ttk.Notebook, ttk.Treeview).

---

### Q24: How would you scale this system to production for real-time Twitter/X monitoring?
**Answer:**  
1. Deploy Stage 1 and Stage 2 as microservices wrapped in Docker containers behind an API Gateway.
2. Use Redis or Kafka streaming queues to ingest live tweet replies and group them by `conversation_id`.
3. Cache frequent bystander embeddings and maintain rolling thread dynamic state in memory.
4. Use ONNX Runtime or TensorRT for sub-5ms inference latency.

---

### Q25: What is your primary contribution beyond the original IEEE Access 2026 paper?
**Answer:**  
1. **Minority Class Resolution:** Solved the paper's 38.9% error rate on *Bullying with High Aggression* via class-balanced focal weighting and conversational dynamic modeling.
2. **Interactive Simulation:** Built the first live Change-of-Mind (CoM) Laboratory enabling interactive manipulation of bystander roles.
3. **Unified Full-Stack Deployment:** Delivered a production-ready Web Dashboard and Desktop Tkinter GUI with automated research benchmark tables, curated benchmark presets, and exportable reports.

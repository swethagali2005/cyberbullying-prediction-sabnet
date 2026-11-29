from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT_ROOT / "Batch-1 PPT.pptx"
OUTPUT = PROJECT_ROOT / "Cyberbullying Prediction Using Machine Learning - Updated.pptx"


def replace_shape_text(shape, text):
    if not hasattr(shape, "text_frame"):
        return
    original_runs = [
        run for paragraph in shape.text_frame.paragraphs for run in paragraph.runs
    ]
    original_font = original_runs[0].font if original_runs else None
    font_name = original_font.name if original_font else "Times New Roman"
    font_size = original_font.size if original_font else Pt(18)
    font_bold = original_font.bold if original_font else True
    shape.text_frame.clear()
    paragraphs = text.split("\n")
    for index, paragraph_text in enumerate(paragraphs):
        paragraph = shape.text_frame.paragraphs[0] if index == 0 else shape.text_frame.add_paragraph()
        run = paragraph.add_run()
        run.text = paragraph_text
        run.font.name = font_name or "Times New Roman"
        run.font.size = font_size or Pt(18)
        run.font.bold = font_bold


def main():
    presentation = Presentation(SOURCE)

    # Correct the project title wherever it appears in the template.
    for slide in presentation.slides:
        for shape in slide.shapes:
            if not hasattr(shape, "text") or not shape.text:
                continue
            if "CYBERBULLING" in shape.text.upper():
                replace_shape_text(shape, shape.text.replace("CYBERBULLING", "CYBERBULLYING"))
            elif "ENGINEERNG" in shape.text:
                replace_shape_text(shape, shape.text.replace("ENGINEERNG", "ENGINEERING"))
            elif "Profressor" in shape.text:
                replace_shape_text(shape, shape.text.replace("Profressor", "Professor"))

    slide_text = {
        3: (
            "Cyberbullying Prediction Using Machine Learning analyzes social-media "
            "conversation threads instead of relying only on isolated posts. The "
            "system uses the CYBY24 dataset and identifies four severity levels: "
            "Normal, Aggression, Bullying with low aggression, and Bullying with "
            "high aggression. It also identifies four bystander roles: Instigator, "
            "Defender, Impartial, and Other. The project delivers a Flask web app, "
            "REST API, Tkinter desktop app, and Change-of-Mind simulator."
        ),
        4: (
            "Existing systems commonly classify standalone tweets using keywords, "
            "TF-IDF, or deep-learning models. The CYBY24 base approach introduced "
            "thread-based analysis, but existing limitations remain: replies may "
            "propagate classification errors, rare high-aggression cases are hard "
            "to detect, and raw reply identifiers can cause overfitting. Many "
            "research systems also provide only offline evaluation scripts."
        ),
        5: (
            "• Standalone analysis can miss the meaning of a complete conversation\n"
            "• Aggression and targeted cyberbullying are difficult to separate\n"
            "• Bystander roles and peer influence may be ignored\n"
            "• Minority high-aggression samples are under-represented\n"
            "• Incorrect reply-role predictions can affect thread severity\n"
            "• Keyword-only methods struggle with sarcasm and obfuscated abuse\n"
            "• Limited explainability and limited deployment support"
        ),
        6: (
            "The proposed system uses a two-stage machine-learning pipeline. First, "
            "word and character TF-IDF features classify bystander roles. An MSP "
            "confidence filter identifies uncertain predictions. Next, the system "
            "combines main-post features, reply features, sentiment signals, and "
            "conversational dynamics such as defender-to-instigator ratio, toxicity "
            "contagion, reply volume, and polarization shift. A severity classifier "
            "then produces a four-class prediction and moderation recommendation. "
            "The system also supports Change-of-Mind analysis, web deployment, "
            "desktop demonstration, and REST API integration."
        ),
        7: (
            "• Uses complete thread context and bystander roles\n"
            "• Provides four fine-grained severity categories\n"
            "• Combines word, character, sentiment, and dynamic features\n"
            "• Filters uncertain intermediate predictions\n"
            "• Prevents thread-level data leakage during evaluation\n"
            "• Provides confidence scores and moderation guidance\n"
            "• Includes Change-of-Mind simulation for demonstrations\n"
            "• Available through web, desktop, and REST API interfaces"
        ),
        9: (
            "Operating System: Windows / Linux\n"
            "Programming Language: Python 3.x\n"
            "Framework: Flask\n"
            "Machine Learning: scikit-learn\n"
            "NLP: TF-IDF, NLTK, sentiment analysis\n"
            "Storage: Joblib model artifacts"
        ),
    }

    for slide_number, text in slide_text.items():
        slide = presentation.slides[slide_number - 1]
        body_shapes = [
            shape for shape in slide.shapes
            if hasattr(shape, "text") and shape.text.strip()
        ]
        if len(body_shapes) >= 2:
            replace_shape_text(body_shapes[-1], text)

    requirements_slide = presentation.slides[8]
    requirements_shapes = [
        shape for shape in requirements_slide.shapes
        if hasattr(shape, "text") and shape.text.strip()
    ]
    if len(requirements_shapes) >= 4:
        replace_shape_text(requirements_shapes[1], slide_text[9])
        replace_shape_text(
            requirements_shapes[3],
            "Processor: Intel Core i3 or better\n"
            "Memory: 8 GB RAM minimum\n"
            "Storage: 5 GB free space\n"
            "Display: 1366 × 768 or higher\n"
            "Network: Required for web/API access",
        )

    flow_slide = presentation.slides[7]
    flow_box = flow_slide.shapes.add_textbox(
        Inches(1.0), Inches(2.1), Inches(11.3), Inches(4.2)
    )
    flow_box.text_frame.word_wrap = True
    flow_box.text_frame.text = (
        "User Input: Main Post + Replies\n"
        "↓\n"
        "Text Cleaning and Normalization\n"
        "↓\n"
        "Stage 1: Bystander Role Classification\n"
        "↓\n"
        "MSP Confidence Filtering\n"
        "↓\n"
        "Conversational Feature Extraction\n"
        "↓\n"
        "Stage 2: Four-Class Severity Prediction\n"
        "↓\n"
        "Confidence, Change of Mind, and Moderation Action"
    )
    for paragraph in flow_box.text_frame.paragraphs:
        for run in paragraph.runs:
            run.font.size = Pt(22)
            run.font.name = "Times New Roman"
            run.font.bold = True

    presentation.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
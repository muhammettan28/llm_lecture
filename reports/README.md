# Course submission report

Upload **`final_report.pdf`** as the single final-project document to the course management system. It contains a clickable link to `https://github.com/muhammettan28/llm_lecture` on its cover. The linked repository must be pushed to GitHub and made public or shared with the lecturer before submission.

The report has seven pages: one cover and six content pages. It includes the course/lecturer/student details, study procedure, data splits, context experiments, accuracy, precision, recall, macro/weighted F1, class-level scores, and confusion matrices for the 4B and 12B k0 tests.

`final_report.docx` is the editable version. `report_template.docx` is the retained source document used by the builder. The builder adds the repository hyperlink, a short reproducibility note, and a compact Linux/Ollama execution guide on content page 3. This guide includes the exact pull/create/run commands and 5/200-sentence tests. It clearly separates the Ollama zero-shot control from the fine-tuned Hugging Face/PEFT results; historical scores are not replaced.

To rebuild from the repository root, use a separate Python 3.12 environment so report packages do not replace research dependencies:

```bash
python3.12 -m venv .venv-report
source .venv-report/bin/activate
python -m pip install -r requirements-report.txt
python scripts/build_report.py
```

For PDF export, install LibreOffice on your own system, then run:

```bash
sudo apt install -y libreoffice-writer
python scripts/build_report.py --pdf
```

Alternatively, open the generated Word file and use Export as PDF, preserving document hyperlinks. The `REPORT_SOFFICE` environment variable can select a specific LibreOffice executable. Always check that the PDF has seven pages and that the cover hyperlink opens the intended repository.

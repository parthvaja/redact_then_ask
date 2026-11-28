#!/usr/bin/env python3
"""Create synthetic sample documents and gold annotation data.

Writes:
  data/samples/<doc_type>_NN.txt  (30 files, 6 per type)
  data/gold/handlabel.jsonl       (30 GoldDoc entries)
  data/gold/qa_template.jsonl     (300 QA pairs)

Every span offset is verified programmatically before writing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "data" / "samples"
GOLD_DIR = ROOT / "data" / "gold"

# ---------------------------------------------------------------------------
# Document texts
# ---------------------------------------------------------------------------

DOCUMENTS: dict[str, dict] = {}

# ---- medical_01 ----------------------------------------------------------
DOCUMENTS["medical_01"] = {
    "doc_type": "medical",
    "text": (
        "DISCHARGE SUMMARY\n"
        "Patient: Margaret Ellen Sullivan  DOB: 03/15/1958  Age: 66\n"
        "MRN: MRN-7842193  Phone: (410) 555-0173\n"
        "Address: 2847 Windmill Lane, Towson, MD 21204\n"
        "Attending Physician: Dr. Samuel R. Okonkwo\n"
        "\n"
        "Date of Admission: 09/02/2024  Date of Discharge: 09/08/2024\n"
        "\n"
        "Diagnosis: Acute exacerbation of chronic obstructive pulmonary disease "
        "(COPD) with right lower lobe pneumonia.\n"
        "\n"
        "Hospital Course: The patient was admitted through the emergency "
        "department with worsening dyspnea and productive cough. Chest X-ray "
        "confirmed right lower lobe consolidation. She was started on IV "
        "ceftriaxone and azithromycin. Supplemental oxygen was provided via "
        "nasal cannula at 2L/min. Symptoms improved steadily over the course "
        "of six days.\n"
        "\n"
        "Discharge Medications: Prednisone 40mg daily taper, Albuterol inhaler "
        "2 puffs q4h PRN, Azithromycin 250mg PO daily x3 days."
    ),
}

# ---- medical_02 ----------------------------------------------------------
DOCUMENTS["medical_02"] = {
    "doc_type": "medical",
    "text": (
        "OPERATIVE NOTE\n"
        "Patient: James Francis Dellacroce  DOB: 11/27/1945  Age: 80\n"
        "MRN: MRN-3310567  Phone: (301) 555-0298\n"
        "Address: 519 Cedar Park Drive, Silver Spring, MD 20910\n"
        "Surgeon: Dr. Priya Anand Mehta\n"
        "\n"
        "Date of Procedure: 10/14/2024\n"
        "\n"
        "Preoperative Diagnosis: Right inguinal hernia, recurrent.\n"
        "Postoperative Diagnosis: Same.\n"
        "\n"
        "Procedure Performed: Open right inguinal hernia repair with mesh "
        "(Lichtenstein technique).\n"
        "\n"
        "Findings: A large indirect hernia sac was identified extending into "
        "the scrotum. The sac was reduced and excised. A polypropylene mesh "
        "was placed and secured with interrupted 2-0 Prolene sutures.\n"
        "\n"
        "Estimated Blood Loss: 25 mL. No complications. The patient tolerated "
        "the procedure well and was transferred to the recovery area in stable "
        "condition.\n"
        "\n"
        "Follow-up: Return visit in two weeks. Call (301) 555-0298 for questions."
    ),
}

# ---- medical_03 ----------------------------------------------------------
DOCUMENTS["medical_03"] = {
    "doc_type": "medical",
    "text": (
        "CONSULTATION REPORT\n"
        "Patient: Reginald Tyrone Washington  DOB: 07/22/1971  Age: 55\n"
        "MRN: MRN-5509231  Phone: (443) 555-0391\n"
        "Address: 1105 Ashford Glen, Catonsville, MD 21228\n"
        "Referring Physician: Dr. Lena M. Kowalski\n"
        "Consulting Physician: Dr. Farhan J. Qureshi\n"
        "\n"
        "Date of Consultation: 11/05/2024\n"
        "\n"
        "Reason for Consultation: Evaluation of persistent lower back pain "
        "refractory to conservative management.\n"
        "\n"
        "History of Present Illness: Mr. Washington is a 55-year-old male "
        "referred by Dr. Kowalski for evaluation of chronic lumbar radiculopathy. "
        "The patient reports progressive pain over the past eight months radiating "
        "to his left lower extremity. Reginald Washington states he has tried "
        "physical therapy at Chesapeake Rehabilitation Associates without relief. "
        "His primary care provider at MedStar Harbor Hospital recommended this "
        "consultation. Dr. Qureshi reviewed prior imaging from Greater Baltimore "
        "Medical Center showing L4-L5 disc herniation.\n"
        "\n"
        "Physical Examination: Positive straight leg raise on the left at 40 "
        "degrees. Decreased sensation in the L5 dermatome. Motor strength 4/5 "
        "left dorsiflexion.\n"
        "\n"
        "Assessment: Lumbar disc herniation at L4-L5 with left L5 radiculopathy.\n"
        "\n"
        "Plan: Recommend lumbar epidural steroid injection. If symptoms persist, "
        "consider MRI-guided microdiscectomy. R. Washington to follow up with "
        "Dr. Kowalski in four weeks."
    ),
}

# ---- medical_04 ----------------------------------------------------------
DOCUMENTS["medical_04"] = {
    "doc_type": "medical",
    "text": (
        "PROGRESS NOTE\n"
        "Patient: Anita Lucia Fernandez-Reyes  DOB: 02/09/1983  Age: 43\n"
        "MRN: MRN-8847120  Phone: (240) 555-0527\n"
        "Address: 3302 Willowbrook Court, Germantown, MD 20874\n"
        "Attending Physician: Dr. Tomas Birke Andersen\n"
        "\n"
        "Date of Visit: 10/28/2024\n"
        "\n"
        "Chief Complaint: Follow-up for gestational diabetes management.\n"
        "\n"
        "Subjective: Mrs. Fernandez-Reyes presents for her 32-week prenatal "
        "visit. Anita reports good dietary compliance since her diagnosis at "
        "Shady Grove Adventist Hospital. She has been monitoring fasting glucose "
        "levels at home. Her husband, Carlos Fernandez, confirms that the family "
        "has adjusted meal plans accordingly. The patient was previously seen by "
        "Dr. Andersen at Montgomery Women's Health Associates for routine "
        "prenatal care. A. Fernandez-Reyes denies any episodes of hypoglycemia.\n"
        "\n"
        "Objective: Blood pressure 118/74 mmHg, weight 162 lbs, fundal height "
        "32 cm. Fasting glucose log reviewed: average 92 mg/dL, range 78-108.\n"
        "\n"
        "Assessment: Gestational diabetes, well controlled on diet.\n"
        "\n"
        "Plan: Continue current diet and glucose monitoring. Return in two weeks. "
        "If fasting levels exceed 105 on three or more occasions, initiate "
        "insulin therapy. Refer to Bethesda Perinatal Specialists for a growth "
        "ultrasound at 36 weeks."
    ),
}

# ---- medical_05 ----------------------------------------------------------
DOCUMENTS["medical_05"] = {
    "doc_type": "medical",
    "text": (
        "EMERGENCY DEPARTMENT NOTE\n"
        "Patient: Benjamin Kwame Asante  DOB: 12/03/1990  Age: 33\n"
        "MRN: MRN-2214789  Phone: (410) 555-0668\n"
        "Address: 780 Oriole Parkway, Apt 4B, Baltimore, MD 21218\n"
        "Emergency Physician: Dr. Claire Suzanne Lemieux\n"
        "\n"
        "Date of Visit: 11/18/2024  Arrival Time: 02:47 AM\n"
        "\n"
        "Chief Complaint: Acute chest pain with shortness of breath.\n"
        "\n"
        "History of Present Illness: B. Asante is a 33-year-old male who "
        "presented to the Johns Hopkins Bayview emergency department via "
        "ambulance with sudden-onset substernal chest pain beginning at "
        "approximately 01:30 AM. The patient rates pain 8/10. Benjamin Asante "
        "denies prior cardiac history. His emergency contact, Nadia Asante, "
        "was notified. Dr. Lemieux consulted with the on-call cardiologist, "
        "Dr. Marcus Whitfield, at University of Maryland Medical Center.\n"
        "\n"
        "Examination: Heart rate 112 bpm, BP 148/92, SpO2 96% on room air. "
        "Chest auscultation reveals no murmurs. ECG shows ST-segment elevation "
        "in leads V1-V4.\n"
        "\n"
        "Assessment: ST-elevation myocardial infarction (STEMI), anterior wall.\n"
        "\n"
        "Disposition: Emergent transfer to cardiac catheterization lab. "
        "Mr. Asante was given aspirin 325mg, heparin bolus, and ticagrelor 180mg "
        "loading dose. Claire Lemieux discussed the case with the interventional "
        "team at Harbor Hospital."
    ),
}

# ---- medical_06 ----------------------------------------------------------
DOCUMENTS["medical_06"] = {
    "doc_type": "medical",
    "text": (
        "PSYCHIATRIC EVALUATION\n"
        "Patient: Diane Lorraine Ostrowski  DOB: 06/18/1965  Age: 61\n"
        "MRN: MRN-6673041  Phone: (301) 555-0845\n"
        "Address: 42 Briarcliff Road, Rockville, MD 20850\n"
        "Psychiatrist: Dr. Amir Hassan Nazari\n"
        "\n"
        "Date of Evaluation: 11/12/2024\n"
        "\n"
        "Referral Source: Primary care physician Dr. Susan Halliday at "
        "Potomac Internal Medicine.\n"
        "\n"
        "Presenting Problem: Mrs. Ostrowski was referred for persistent "
        "depressive symptoms and insomnia lasting approximately six months. "
        "Diane Ostrowski reports loss of interest in activities she previously "
        "enjoyed. Her daughter, Rebecca Ostrowski, accompanied her and "
        "corroborated the history. The patient was previously evaluated by "
        "Dr. Nazari at Suburban Psychiatric Associates three years ago for "
        "adjustment disorder.\n"
        "\n"
        "Mental Status Examination: D. Ostrowski is alert and oriented to "
        "person, place, and time. Affect is flat. Speech is slow but coherent. "
        "No suicidal or homicidal ideation. Thought process is linear.\n"
        "\n"
        "Diagnosis: Major depressive disorder, recurrent, moderate severity.\n"
        "\n"
        "Plan: Start sertraline 50mg daily. Refer to cognitive behavioral "
        "therapy at Rockville Counseling Center. Follow up with Dr. Nazari in "
        "three weeks. Ms. Ostrowski consented to the treatment plan."
    ),
}

# ---- contract_01 ---------------------------------------------------------
DOCUMENTS["contract_01"] = {
    "doc_type": "contract",
    "text": (
        "SERVICE AGREEMENT\n"
        "Agreement No.: CASE-2024-08817\n"
        "Date: August 1, 2024\n"
        "\n"
        "This Service Agreement is entered into by and between Greenfield "
        "Consulting Group, LLC, located at 1200 Commerce Boulevard, Suite 400, "
        'Reston, VA 20190 ("Provider"), and Sandra K. Whitmore, individually, '
        'residing at 743 Maple Crest Road, Falls Church, VA 22046 ("Client").\n'
        "\n"
        "1. SCOPE OF SERVICES. Provider agrees to deliver market research and "
        "competitive analysis services as described in Exhibit A.\n"
        "\n"
        "2. TERM. This Agreement commences on August 1, 2024 and terminates on "
        "January 31, 2025, unless extended by mutual written consent.\n"
        "\n"
        "3. COMPENSATION. Client shall pay Provider a fixed fee of $45,000, "
        "payable in three equal installments.\n"
        "\n"
        "4. CONTACT. All notices shall be sent to: sandra.whitmore@email.net.\n"
        "\n"
        "IN WITNESS WHEREOF, the parties have executed this Agreement as of "
        "the date first written above.\n"
        "\n"
        "Provider: Thomas J. Greenfield, Managing Partner\n"
        "Client: Sandra K. Whitmore"
    ),
}

# ---- contract_02 ---------------------------------------------------------
DOCUMENTS["contract_02"] = {
    "doc_type": "contract",
    "text": (
        "CONSULTING AGREEMENT\n"
        "Reference: CASE-2024-11503\n"
        "Effective Date: October 15, 2024\n"
        "\n"
        "Between: Apex Data Solutions, Inc., with principal offices at "
        '8900 Technology Parkway, Suite 210, Columbia, MD 21046 ("Consultant"), '
        "and Robert M. Vasquez, residing at 334 Birchwood Terrace, Ellicott "
        'City, MD 21043 ("Client").\n'
        "\n"
        "1. SERVICES. Consultant shall provide data migration and analytics "
        "platform implementation services for the Client's existing customer "
        "relationship management system.\n"
        "\n"
        "2. DURATION. This Agreement is effective from October 15, 2024 "
        "through April 14, 2025.\n"
        "\n"
        "3. FEES. Client agrees to pay Consultant $72,000 in monthly "
        "installments of $12,000.\n"
        "\n"
        "4. NOTICES. Electronic notices: robert.vasquez@techinbox.com.\n"
        "\n"
        "Signed on behalf of the parties:\n"
        "Consultant: Nina Chen, CEO, Apex Data Solutions, Inc.\n"
        "Client: Robert M. Vasquez"
    ),
}

# ---- contract_03 ---------------------------------------------------------
DOCUMENTS["contract_03"] = {
    "doc_type": "contract",
    "text": (
        "MASTER SERVICES AGREEMENT\n"
        "Contract No.: CASE-2024-15290\n"
        "Date: September 20, 2024\n"
        "\n"
        'This Master Services Agreement ("MSA") is entered into by and between '
        "Hargrove & Whitfield Legal Partners, LLP, with offices at "
        "5100 Wisconsin Avenue NW, Suite 800, Washington, DC 20016 "
        '("Provider"), and Clearwater Environmental Technologies, Inc., '
        "with principal offices at 2250 Research Boulevard, Rockville, MD 20850 "
        '("Client").\n'
        "\n"
        "Provider agrees to furnish regulatory compliance consulting services "
        "to Clearwater Environmental. The engagement will be supervised by "
        "Jonathan R. Hargrove, Senior Partner at Hargrove & Whitfield. "
        "The Client's designated contact is Michelle Tran-Nguyen, VP of "
        "Regulatory Affairs at Clearwater Environmental Technologies.\n"
        "\n"
        "1. TERM. This MSA commences on September 20, 2024 and runs through "
        "March 19, 2025.\n"
        "\n"
        "2. COMPENSATION. Client shall pay Provider $96,000, billed monthly "
        "at $16,000.\n"
        "\n"
        "3. NOTICES. All legal notices to Provider: j.hargrove@hwlegal.com. "
        "All project notices to Client: m.trannguyen@clearwaterenv.com.\n"
        "\n"
        "4. GOVERNING LAW. This Agreement shall be governed by the laws of the "
        "District of Columbia.\n"
        "\n"
        "IN WITNESS WHEREOF:\n"
        "Provider: J. Hargrove, Senior Partner, Hargrove & Whitfield Legal Partners\n"
        "Client: Michelle Tran-Nguyen, Clearwater Environmental Technologies, Inc."
    ),
}

# ---- contract_04 ---------------------------------------------------------
DOCUMENTS["contract_04"] = {
    "doc_type": "contract",
    "text": (
        "INDEPENDENT CONTRACTOR AGREEMENT\n"
        "Agreement ID: CASE-2024-17842\n"
        "Effective Date: November 1, 2024\n"
        "\n"
        "This Independent Contractor Agreement is made between Ridgeline "
        "Software Dynamics, LLC, located at 7700 Old Georgetown Road, Suite 300, "
        'Bethesda, MD 20814 ("Company"), and Priya Deshpande, an independent '
        "contractor residing at 1456 Foxhall Crescent, Potomac, MD 20854 "
        '("Contractor").\n'
        "\n"
        "Company, also referred to as Ridgeline Software or RSD herein, engages "
        "the Contractor to develop a machine learning inference engine for "
        "the Company's SaaS platform. P. Deshpande shall deliver all code and "
        "documentation in accordance with the technical specifications.\n"
        "\n"
        "1. TERM. This Agreement is effective from November 1, 2024 through "
        "April 30, 2025.\n"
        "\n"
        "2. COMPENSATION. Company shall pay Contractor $125 per hour, not to "
        "exceed $60,000 total. Invoices submitted to accounts@ridgelinesoftware.com.\n"
        "\n"
        "3. CONTACT. Contractor may be reached at priya.deshpande@techmail.dev. "
        "Company project lead is Marcus T. Blaine, CTO of Ridgeline Software "
        "Dynamics.\n"
        "\n"
        "4. INTELLECTUAL PROPERTY. All work product belongs to Ridgeline Software "
        "Dynamics, LLC upon delivery.\n"
        "\n"
        "Signed:\n"
        "Company: Marcus T. Blaine, CTO, Ridgeline Software Dynamics, LLC\n"
        "Contractor: Priya Deshpande"
    ),
}

# ---- contract_05 ---------------------------------------------------------
DOCUMENTS["contract_05"] = {
    "doc_type": "contract",
    "text": (
        "NON-DISCLOSURE AGREEMENT\n"
        "NDA Reference: CASE-2024-20015\n"
        "Date: October 8, 2024\n"
        "\n"
        "This Non-Disclosure Agreement is entered into by and between "
        "Thornton Biomedical Research Group, Inc., located at "
        "9400 Key West Avenue, Suite 150, Rockville, MD 20850 "
        '("Disclosing Party"), and Yolanda Beatrice Chambers, an individual '
        "consultant residing at 821 Lakeview Drive, Annapolis, MD 21403 "
        '("Receiving Party").\n'
        "\n"
        "Thornton Biomedical, hereinafter also referred to as TBRG, intends to "
        "share confidential clinical trial data with Ms. Chambers for the "
        "purpose of statistical analysis consulting. Y. Chambers agrees to "
        "maintain strict confidentiality of all materials provided by "
        "Thornton Biomedical Research Group.\n"
        "\n"
        "1. TERM. This NDA remains in effect from October 8, 2024 through "
        "October 7, 2026.\n"
        "\n"
        "2. OBLIGATIONS. The Receiving Party shall not disclose any confidential "
        "information to third parties without prior written consent of TBRG.\n"
        "\n"
        "3. CONTACTS. Disclosing Party representative: Dr. Franklin W. Thornton, "
        "Chief Scientific Officer, f.thornton@thorntonbio.com. Receiving Party: "
        "yolanda.chambers@statconsult.net.\n"
        "\n"
        "4. REMEDIES. Any breach shall entitle the Disclosing Party to seek "
        "injunctive relief in addition to monetary damages.\n"
        "\n"
        "Executed:\n"
        "Disclosing Party: Franklin W. Thornton, Thornton Biomedical Research Group\n"
        "Receiving Party: Yolanda B. Chambers"
    ),
}

# ---- contract_06 ---------------------------------------------------------
DOCUMENTS["contract_06"] = {
    "doc_type": "contract",
    "text": (
        "LICENSING AGREEMENT\n"
        "License No.: CASE-2024-22438\n"
        "Effective Date: December 1, 2024\n"
        "\n"
        "This Licensing Agreement is made between Obsidian Cloud Systems, Inc., "
        "with principal offices at 3300 North Fairfax Drive, Arlington, VA 22201 "
        '("Licensor"), and Waverly Municipal Water Authority, located at '
        '1600 Town Center Boulevard, Waverly, VA 23890 ("Licensee").\n'
        "\n"
        "Obsidian Cloud, also referred to as OCS, grants the Licensee a "
        "non-exclusive license to use the HydroWatch monitoring platform. "
        "The agreement was negotiated by Gerald K. Matsumoto, VP of Sales at "
        "Obsidian Cloud Systems, and Dawn Ramirez-Collins, Director of "
        "Operations at Waverly Municipal Water Authority.\n"
        "\n"
        "1. TERM. This license is effective from December 1, 2024 through "
        "November 30, 2027.\n"
        "\n"
        "2. FEES. Licensee shall pay Licensor an annual fee of $84,000, "
        "payable quarterly at $21,000.\n"
        "\n"
        "3. CONTACTS. Licensor: g.matsumoto@obsidiancloud.com. "
        "Licensee: d.ramirezcollins@waverlywater.gov. Technical support: "
        "support@obsidiancloud.com.\n"
        "\n"
        "4. LIMITATION OF LIABILITY. Licensor's total liability shall not "
        "exceed the annual license fee paid by Licensee.\n"
        "\n"
        "Signed:\n"
        "Licensor: G. Matsumoto, Obsidian Cloud Systems, Inc.\n"
        "Licensee: Dawn Ramirez-Collins, Waverly Municipal Water Authority"
    ),
}

# ---- resume_01 -----------------------------------------------------------
DOCUMENTS["resume_01"] = {
    "doc_type": "resume",
    "text": (
        "DAVID ALEXANDER BROOKS\n"
        "4521 Riverside Terrace, Baltimore, MD 21230\n"
        "david.brooks@protonmail.com | (443) 555-0187\n"
        "LinkedIn: https://linkedin.com/in/davidabrooks\n"
        "\n"
        "PROFESSIONAL SUMMARY\n"
        "Data engineer with 8 years of experience designing scalable ETL "
        "pipelines and cloud data warehouses. Proficient in Python, SQL, "
        "Apache Spark, and AWS.\n"
        "\n"
        "EXPERIENCE\n"
        "Senior Data Engineer, Meridian Analytics Corp., Baltimore, MD\n"
        "June 2019 - Present\n"
        "- Architected a real-time streaming pipeline processing 2M events/day.\n"
        "- Reduced query latency by 60% through partition optimization.\n"
        "\n"
        "Data Engineer, NovaBridge Technologies, Reston, VA\n"
        "March 2016 - May 2019\n"
        "- Built ETL workflows using Apache Airflow and Spark on EMR.\n"
        "- Migrated 15TB legacy Oracle database to Amazon Redshift.\n"
        "\n"
        "EDUCATION\n"
        "M.S. Computer Science, University of Maryland, Baltimore County, 2016\n"
        "B.S. Mathematics, Towson University, 2014"
    ),
}

# ---- resume_02 -----------------------------------------------------------
DOCUMENTS["resume_02"] = {
    "doc_type": "resume",
    "text": (
        "ELENA MARIA PETROV\n"
        "1038 Harbor View Court, Annapolis, MD 21401\n"
        "elena.petrov@mailhub.org | (240) 555-0342\n"
        "Portfolio: https://elenapetrov.dev/portfolio\n"
        "\n"
        "SUMMARY\n"
        "Full-stack software engineer with 5 years of experience in web "
        "application development. Skilled in React, Node.js, TypeScript, "
        "and PostgreSQL.\n"
        "\n"
        "WORK EXPERIENCE\n"
        "Software Engineer II, Clearpath Digital, Annapolis, MD\n"
        "January 2021 - Present\n"
        "- Led migration of monolithic PHP application to microservices.\n"
        "- Implemented CI/CD pipelines reducing deployment time by 75%.\n"
        "\n"
        "Junior Developer, Bayside Software Co., Columbia, MD\n"
        "August 2019 - December 2020\n"
        "- Developed REST APIs serving 500K daily requests.\n"
        "- Created automated testing suite with 92% code coverage.\n"
        "\n"
        "EDUCATION\n"
        "B.S. Computer Science, University of Maryland, College Park, 2019\n"
        "\n"
        "CERTIFICATIONS\n"
        "AWS Certified Solutions Architect - Associate, March 2022"
    ),
}

# ---- resume_03 -----------------------------------------------------------
DOCUMENTS["resume_03"] = {
    "doc_type": "resume",
    "text": (
        "KWAME NANA ACHEAMPONG\n"
        "2914 Liberty Heights Avenue, Baltimore, MD 21215\n"
        "kwame.acheampong@devmail.io | (667) 555-0214\n"
        "GitHub: https://github.com/kwameacheampong\n"
        "\n"
        "PROFESSIONAL SUMMARY\n"
        "DevOps engineer with 6 years of experience in cloud infrastructure "
        "and CI/CD automation. Expertise in Kubernetes, Terraform, and AWS.\n"
        "\n"
        "EXPERIENCE\n"
        "Lead DevOps Engineer, Ironclad Security Solutions, Hanover, MD\n"
        "April 2021 - Present\n"
        "- Designed zero-trust network architecture serving 300+ microservices.\n"
        "- Reduced infrastructure costs by 40% through container optimization.\n"
        "- K. Acheampong manages a team of four infrastructure engineers.\n"
        "\n"
        "DevOps Engineer, Brightwave Communications, Columbia, MD\n"
        "July 2018 - March 2021\n"
        "- Implemented GitOps workflows using ArgoCD and Flux.\n"
        "- Automated disaster recovery achieving 99.99% uptime SLA.\n"
        "\n"
        "EDUCATION\n"
        "B.S. Information Systems, University of Maryland, Baltimore County, 2018\n"
        "\n"
        "REFERENCES\n"
        "Available upon request. Professional references include supervisors "
        "at Ironclad Security and Brightwave Communications who can speak to "
        "Kwame Acheampong's technical leadership and reliability."
    ),
}

# ---- resume_04 -----------------------------------------------------------
DOCUMENTS["resume_04"] = {
    "doc_type": "resume",
    "text": (
        "SARAH ELIZABETH McINTYRE\n"
        "657 Windermere Lane, Severna Park, MD 21146\n"
        "s.mcintyre@protonmail.com | (410) 555-0493\n"
        "LinkedIn: https://linkedin.com/in/sarahmcintyre\n"
        "\n"
        "SUMMARY\n"
        "Product manager with 10 years of experience leading cross-functional "
        "teams in B2B SaaS. Skilled in agile methodologies, roadmap planning, "
        "and stakeholder management.\n"
        "\n"
        "EXPERIENCE\n"
        "Senior Product Manager, Vanguard Analytics Group, Baltimore, MD\n"
        "January 2020 - Present\n"
        "- Launched three enterprise products generating $4.2M ARR.\n"
        "- S. McIntyre led product discovery for the flagship analytics suite.\n"
        "\n"
        "Product Manager, Helix Cloud Platforms, Reston, VA\n"
        "March 2017 - December 2019\n"
        "- Managed a product portfolio serving 200+ enterprise clients.\n"
        "- Sarah McIntyre coordinated with engineering teams across two offices.\n"
        "\n"
        "Associate Product Manager, TerraFirma Software, Tysons, VA\n"
        "June 2014 - February 2017\n"
        "- Conducted user research and competitive analysis for GIS products.\n"
        "\n"
        "EDUCATION\n"
        "MBA, Georgetown University, 2014\n"
        "B.A. Economics, University of Virginia, 2012\n"
        "\n"
        "REFERENCES\n"
        "Dr. Harriet Vandermeer, VP Engineering at Vanguard Analytics Group, "
        "can attest to McIntyre's cross-functional leadership abilities."
    ),
}

# ---- resume_05 -----------------------------------------------------------
DOCUMENTS["resume_05"] = {
    "doc_type": "resume",
    "text": (
        "JORGE LUIS CASTILLO-VEGA\n"
        "4188 Eastern Avenue, Apt 7C, Baltimore, MD 21224\n"
        "jorge.castillo@inbox.dev | (443) 555-0776\n"
        "Portfolio: https://jorgecastillo.design/work\n"
        "\n"
        "PROFESSIONAL SUMMARY\n"
        "UX designer with 7 years of experience creating user-centered designs "
        "for enterprise and consumer applications. Proficient in Figma, "
        "Sketch, and usability testing methodologies.\n"
        "\n"
        "EXPERIENCE\n"
        "Senior UX Designer, Pinnacle Digital Agency, Washington, DC\n"
        "September 2020 - Present\n"
        "- Redesigned checkout flow increasing conversion by 28%.\n"
        "- J. Castillo-Vega mentors two junior designers on the team.\n"
        "\n"
        "UX Designer, Redstone Interactive, Baltimore, MD\n"
        "May 2017 - August 2020\n"
        "- Conducted 150+ user interviews across three product lines.\n"
        "- Jorge Castillo-Vega created the design system adopted company-wide.\n"
        "\n"
        "EDUCATION\n"
        "M.F.A. Interaction Design, Maryland Institute College of Art, 2017\n"
        "B.A. Visual Communication, Towson University, 2015\n"
        "\n"
        "REFERENCES\n"
        "Laura Chen, Creative Director at Pinnacle Digital Agency, supervised "
        "Castillo-Vega's work on the enterprise platform redesign."
    ),
}

# ---- resume_06 -----------------------------------------------------------
DOCUMENTS["resume_06"] = {
    "doc_type": "resume",
    "text": (
        "FATIMA ZAHRA BENALI\n"
        "1920 Charles Street, Apt 12A, Baltimore, MD 21218\n"
        "f.benali@securemail.org | (667) 555-0338\n"
        "LinkedIn: https://linkedin.com/in/fatimabenali\n"
        "\n"
        "SUMMARY\n"
        "Cybersecurity analyst with 4 years of experience in threat detection, "
        "incident response, and security operations. Holds CISSP and CEH "
        "certifications.\n"
        "\n"
        "WORK EXPERIENCE\n"
        "Security Analyst II, Sentinel Defense Corp., Fort Meade, MD\n"
        "March 2022 - Present\n"
        "- Investigated 400+ security incidents annually across DoD networks.\n"
        "- F. Benali developed automated threat-hunting playbooks using SOAR.\n"
        "\n"
        "Junior Security Analyst, Atlantic Cyber Solutions, Annapolis, MD\n"
        "June 2020 - February 2022\n"
        "- Monitored SIEM alerts and performed triage on 50+ daily events.\n"
        "- Fatima Benali authored the incident response runbook adopted by "
        "the SOC team.\n"
        "\n"
        "EDUCATION\n"
        "B.S. Cybersecurity, University of Maryland Global Campus, 2020\n"
        "\n"
        "CERTIFICATIONS\n"
        "CISSP, January 2023\n"
        "Certified Ethical Hacker (CEH), August 2021\n"
        "\n"
        "REFERENCES\n"
        "Major Thomas Reardon, Sentinel Defense Corp., supervised Benali's "
        "classified threat analysis work and can verify her clearance status."
    ),
}

# ---- email_01 ------------------------------------------------------------
DOCUMENTS["email_01"] = {
    "doc_type": "email",
    "text": (
        "From: Patricia Huang <patricia.huang@crownpartners.com>\n"
        "To: Michael O'Brien <michael.obrien@bluelinelogistics.com>\n"
        "Date: September 12, 2024\n"
        "Subject: Q3 Partnership Review\n"
        "\n"
        "Dear Michael,\n"
        "\n"
        "Thank you for taking the time to meet with our team at Crown "
        "Partners last Thursday. We were impressed with Blue Line Logistics' "
        "proposal for the mid-Atlantic distribution expansion.\n"
        "\n"
        "As discussed, we would like to schedule a follow-up call for the "
        "week of September 23, 2024. Please coordinate with my assistant, "
        "Karen Liu, at karen.liu@crownpartners.com or (202) 555-0461.\n"
        "\n"
        "I have attached the revised cost projections and the draft SLA for "
        "your review. Please send your comments by September 20, 2024.\n"
        "\n"
        "Best regards,\n"
        "Patricia Huang\n"
        "Director of Strategic Partnerships\n"
        "Crown Partners\n"
        "Direct: (202) 555-0119"
    ),
}

# ---- email_02 ------------------------------------------------------------
DOCUMENTS["email_02"] = {
    "doc_type": "email",
    "text": (
        "From: Derek Lawson <derek.lawson@quantumventures.io>\n"
        "To: Angela Foster <angela.foster@brighthorizon.edu>\n"
        "Date: November 4, 2024\n"
        "Subject: Research Collaboration Proposal\n"
        "\n"
        "Dear Angela,\n"
        "\n"
        "I am writing on behalf of Quantum Ventures to explore a potential "
        "collaboration with Bright Horizon University's artificial "
        "intelligence research lab.\n"
        "\n"
        "Our team has developed a novel approach to federated learning that "
        "we believe could benefit from academic partnership. We would like to "
        "propose a 12-month joint research initiative beginning January 2025.\n"
        "\n"
        "Could we arrange a call next week? You can reach me at "
        "(571) 555-0284 or reply to this email. My colleague, Dr. Yusuf "
        "Osman, will also join; his email is yusuf.osman@quantumventures.io.\n"
        "\n"
        "Looking forward to your response.\n"
        "\n"
        "Sincerely,\n"
        "Derek Lawson\n"
        "VP of Research, Quantum Ventures"
    ),
}

# ---- email_03 ------------------------------------------------------------
DOCUMENTS["email_03"] = {
    "doc_type": "email",
    "text": (
        "From: Nathaniel R. Prescott <n.prescott@harborcapital.com>\n"
        "To: Lilian Okafor-Adams <lilian.okafor@brightsideconsulting.com>\n"
        "CC: James Whitaker <j.whitaker@harborcapital.com>\n"
        "Date: October 29, 2024\n"
        "Subject: Due Diligence Update - Trident Acquisition\n"
        "\n"
        "Dear Lilian,\n"
        "\n"
        "I wanted to provide an update on the due diligence process for the "
        "proposed acquisition of Trident Manufacturing Partners. Harbor Capital "
        "Advisors has completed the initial financial review, and our team "
        "identified several areas requiring further analysis.\n"
        "\n"
        "Prescott has asked James Whitaker from our valuation group to compile "
        "the revised projections. J. Whitaker will coordinate directly with "
        "your team at Brightside Consulting Group to schedule the data room "
        "review. Lilian Okafor-Adams should expect his call by Thursday.\n"
        "\n"
        "Additionally, Nate Prescott discussed the timeline with Trident's CFO, "
        "Victoria Langford, at their headquarters in Richmond, Virginia. "
        "V. Langford confirmed that all requested financial statements will "
        "be available by November 8, 2024.\n"
        "\n"
        "Please direct any questions to Prescott at (202) 555-0733 or "
        "Whitaker at (202) 555-0891.\n"
        "\n"
        "Best regards,\n"
        "Nathaniel Prescott\n"
        "Managing Director, Harbor Capital Advisors\n"
        "1750 K Street NW, Suite 600, Washington, DC 20006"
    ),
}

# ---- email_04 ------------------------------------------------------------
DOCUMENTS["email_04"] = {
    "doc_type": "email",
    "text": (
        "From: Ingrid Solveig Haugen <ingrid.haugen@nordicanalytics.com>\n"
        "To: Desmond Kweku Appiah <d.appiah@federaltechsolutions.gov>\n"
        "Date: November 15, 2024\n"
        "Subject: Quarterly Security Audit Results\n"
        "\n"
        "Dear Desmond,\n"
        "\n"
        "I am writing to share the results of the Q3 security audit conducted "
        "by Nordic Analytics for Federal Tech Solutions. As you know, our team "
        "has been engaged since March to provide continuous security monitoring.\n"
        "\n"
        "Ms. Haugen presented the preliminary findings to your CISO, Ronald "
        "Park, last Friday at the Federal Tech Solutions campus in Springfield, "
        "Virginia. R. Park has approved the remediation timeline we proposed.\n"
        "\n"
        "Ingrid Haugen recommends scheduling a follow-up technical review with "
        "your infrastructure team. My colleague, Dr. Sven Lindqvist at "
        "Nordic Analytics, will lead the network penetration assessment. "
        "Lindqvist can be reached at s.lindqvist@nordicanalytics.com.\n"
        "\n"
        "Appiah, please confirm availability for the week of December 2, 2024. "
        "You can call me at (703) 555-0412 or reply to this thread.\n"
        "\n"
        "Warm regards,\n"
        "Ingrid S. Haugen\n"
        "Principal Security Consultant, Nordic Analytics\n"
        "8100 Boone Boulevard, Suite 420, Vienna, VA 22182"
    ),
}

# ---- email_05 ------------------------------------------------------------
DOCUMENTS["email_05"] = {
    "doc_type": "email",
    "text": (
        "From: Tomoko Ishikawa <t.ishikawa@crescentpharma.com>\n"
        "To: Dr. Lawrence E. Bradshaw <l.bradshaw@umms.edu>\n"
        "CC: Amanda Griggs <a.griggs@crescentpharma.com>\n"
        "Date: November 22, 2024\n"
        "Subject: Clinical Trial Phase II Data Sharing\n"
        "\n"
        "Dear Dr. Bradshaw,\n"
        "\n"
        "Thank you for agreeing to serve as an external reviewer for Crescent "
        "Pharmaceuticals' Phase II trial of CRX-4420. Ishikawa and the "
        "regulatory team have prepared the anonymized dataset for your review.\n"
        "\n"
        "Tomoko Ishikawa will send the encrypted files via our secure portal. "
        "Lawrence Bradshaw should receive access credentials within 48 hours. "
        "Dr. Bradshaw's review is expected to take approximately three weeks.\n"
        "\n"
        "Amanda Griggs from our biostatistics division at Crescent Pharma will "
        "be your primary point of contact. Griggs can be reached at "
        "(301) 555-0654 or a.griggs@crescentpharma.com.\n"
        "\n"
        "T. Ishikawa appreciates your willingness to participate. The trial "
        "site at University of Maryland Medical System in Baltimore has "
        "enrolled 240 participants to date.\n"
        "\n"
        "Respectfully,\n"
        "Tomoko Ishikawa\n"
        "Director of Clinical Operations, Crescent Pharmaceuticals\n"
        "4500 East-West Highway, Bethesda, MD 20814"
    ),
}

# ---- email_06 ------------------------------------------------------------
DOCUMENTS["email_06"] = {
    "doc_type": "email",
    "text": (
        "From: Alejandro Vega-Cruz <a.vegacruz@titaniumconstruction.com>\n"
        "To: Brenda Fay O'Connell <brenda.oconnell@cityofbaltimore.gov>\n"
        "Date: December 3, 2024\n"
        "Subject: Harbor Point Mixed-Use Development Proposal\n"
        "\n"
        "Dear Ms. O'Connell,\n"
        "\n"
        "Titanium Construction Group is pleased to submit our proposal for the "
        "Harbor Point mixed-use development project. Vega-Cruz has worked with "
        "our urban planning team at Titanium Construction to prepare a "
        "comprehensive design that meets the city's sustainability requirements.\n"
        "\n"
        "Alejandro Vega-Cruz and project architect Simone Delacroix presented "
        "the preliminary designs to the Baltimore Development Corporation last "
        "Tuesday. S. Delacroix's renderings are attached for your review.\n"
        "\n"
        "Brenda O'Connell's office requested cost estimates by mid-December. "
        "A. Vega-Cruz confirms we will deliver the final proposal by "
        "December 16, 2024.\n"
        "\n"
        "Our structural engineering partner, Keystone Engineering Associates "
        "in Towson, has completed the feasibility study. Please contact "
        "Vega-Cruz at (410) 555-0922 or Delacroix at (410) 555-0937 with "
        "any questions.\n"
        "\n"
        "Sincerely,\n"
        "Alejandro Vega-Cruz\n"
        "VP of Development, Titanium Construction Group\n"
        "2200 Broening Highway, Baltimore, MD 21224"
    ),
}

# ---- court_case_01 -------------------------------------------------------
DOCUMENTS["court_case_01"] = {
    "doc_type": "court_case",
    "text": (
        "UNITED STATES DISTRICT COURT\n"
        "DISTRICT OF MARYLAND\n"
        "\n"
        "CIVIL ACTION NO. CASE-2023-04781\n"
        "\n"
        "HELEN MARIE DAWSON,\n"
        "    Plaintiff,\n"
        "v.\n"
        "PINNACLE INSURANCE GROUP, INC.,\n"
        "    Defendant.\n"
        "\n"
        "MEMORANDUM OPINION\n"
        "Filed: March 22, 2024\n"
        "Before: The Honorable Judge Raymond T. Nakamura\n"
        "\n"
        "Plaintiff Helen Marie Dawson initiated this action on July 10, 2023, "
        "alleging that Pinnacle Insurance Group, Inc. wrongfully denied her "
        "long-term disability claim. Plaintiff's Social Security number "
        "(XXX-XX-4829) was referenced in sealed Exhibit 3.\n"
        "\n"
        "The Court finds that the Defendant's denial letter, dated "
        "February 14, 2023, failed to comply with the notice requirements of "
        "29 U.S.C. 1133. Accordingly, the Defendant's motion for summary "
        "judgment is DENIED.\n"
        "\n"
        "SO ORDERED this 22nd day of March, 2024.\n"
        "Raymond T. Nakamura\n"
        "United States District Judge"
    ),
}

# ---- court_case_02 -------------------------------------------------------
DOCUMENTS["court_case_02"] = {
    "doc_type": "court_case",
    "text": (
        "CIRCUIT COURT FOR BALTIMORE COUNTY\n"
        "STATE OF MARYLAND\n"
        "\n"
        "CASE NO. CASE-2024-09156\n"
        "\n"
        "WALTER EUGENE CAMPBELL,\n"
        "    Plaintiff,\n"
        "v.\n"
        "SUMMIT HEALTHCARE SYSTEMS, LLC,\n"
        "    Defendant.\n"
        "\n"
        "ORDER\n"
        "Filed: June 5, 2024\n"
        "Presiding: The Honorable Judge Carolyn A. Westbrook\n"
        "\n"
        "Plaintiff Walter Eugene Campbell filed this medical malpractice action "
        "on January 8, 2024, alleging that Summit Healthcare Systems, LLC "
        "negligently performed a spinal fusion procedure on December 3, 2023. "
        "Plaintiff's Social Security number (XXX-XX-7136) appears in the "
        "sealed medical records filed as Exhibit 7.\n"
        "\n"
        "Upon review of the submissions, the Court grants Plaintiff's motion "
        "to compel production of the operative notes and denies Defendant's "
        "motion to dismiss.\n"
        "\n"
        "IT IS SO ORDERED this 5th day of June, 2024.\n"
        "Carolyn A. Westbrook\n"
        "Circuit Court Judge"
    ),
}

# ---- court_case_03 -------------------------------------------------------
DOCUMENTS["court_case_03"] = {
    "doc_type": "court_case",
    "text": (
        "UNITED STATES DISTRICT COURT\n"
        "DISTRICT OF MARYLAND\n"
        "\n"
        "CIVIL ACTION NO. CASE-2024-13097\n"
        "\n"
        "MARIA ESPERANZA GUTIERREZ,\n"
        "    Plaintiff,\n"
        "v.\n"
        "ATLANTIC RIDGE FINANCIAL SERVICES, LLC,\n"
        "    Defendant.\n"
        "\n"
        "MEMORANDUM AND ORDER\n"
        "Filed: August 14, 2024\n"
        "Before: The Honorable Judge Dwight Emerson Calloway\n"
        "\n"
        "Plaintiff Maria Esperanza Gutierrez initiated this action on "
        "April 3, 2024, alleging that Atlantic Ridge Financial Services, LLC "
        "violated the Fair Debt Collection Practices Act by contacting "
        "Ms. Gutierrez at her workplace at Chesapeake Bay Trading Company "
        "in Dundalk, Maryland, despite receiving written notice to cease. "
        "Gutierrez's Social Security number (XXX-XX-5513) was filed under seal.\n"
        "\n"
        "Atlantic Ridge Financial, hereinafter referred to as ARFS, moved to "
        "dismiss on the grounds of improper service. Judge Calloway finds that "
        "service was properly effectuated and denies the motion. The Court "
        "further orders that Atlantic Ridge Financial Services produce all "
        "call records within thirty days.\n"
        "\n"
        "SO ORDERED this 14th day of August, 2024.\n"
        "Dwight E. Calloway\n"
        "United States District Judge"
    ),
}

# ---- court_case_04 -------------------------------------------------------
DOCUMENTS["court_case_04"] = {
    "doc_type": "court_case",
    "text": (
        "CIRCUIT COURT FOR HOWARD COUNTY\n"
        "STATE OF MARYLAND\n"
        "\n"
        "CASE NO. CASE-2024-16403\n"
        "\n"
        "TERRENCE WAYNE MITCHELL,\n"
        "    Plaintiff,\n"
        "v.\n"
        "CRESTWOOD PROPERTY MANAGEMENT GROUP, INC.,\n"
        "    Defendant.\n"
        "\n"
        "OPINION\n"
        "Filed: September 30, 2024\n"
        "Presiding: The Honorable Judge Patricia Louann Hendricks\n"
        "\n"
        "Plaintiff Terrence Wayne Mitchell brings this housing discrimination "
        "action against Crestwood Property Management Group, Inc. under the "
        "Fair Housing Act. Mr. Mitchell alleges that Crestwood Property "
        "Management denied his rental application for a unit at 1540 Maple "
        "Lawn Boulevard, Fulton, MD 20759, based on race. T. Mitchell's "
        "Social Security number (XXX-XX-8842) is contained in sealed records.\n"
        "\n"
        "Mitchell was represented by attorney Nicole Ambrose-Sterling of "
        "Sterling & Kapoor Legal Associates in Columbia, Maryland. Crestwood "
        "Property Management Group was represented by Daniel Voss of "
        "Voss & Callahan, LLP. Judge Hendricks finds sufficient evidence to "
        "proceed to trial.\n"
        "\n"
        "IT IS SO ORDERED this 30th day of September, 2024.\n"
        "Patricia L. Hendricks\n"
        "Circuit Court Judge"
    ),
}

# ---- court_case_05 -------------------------------------------------------
DOCUMENTS["court_case_05"] = {
    "doc_type": "court_case",
    "text": (
        "UNITED STATES DISTRICT COURT\n"
        "DISTRICT OF MARYLAND\n"
        "\n"
        "CIVIL ACTION NO. CASE-2024-19550\n"
        "\n"
        "CONSTANCE ELAINE FUJIMOTO,\n"
        "    Plaintiff,\n"
        "v.\n"
        "MERIDIAN HEALTHCARE SOLUTIONS, INC.,\n"
        "    Defendant.\n"
        "\n"
        "ORDER ON MOTION FOR PRELIMINARY INJUNCTION\n"
        "Filed: October 25, 2024\n"
        "Before: The Honorable Judge Samuel Obi Achebe\n"
        "\n"
        "Plaintiff Constance Elaine Fujimoto filed this action on "
        "July 15, 2024, alleging wrongful termination from Meridian Healthcare "
        "Solutions, Inc. in violation of the Family and Medical Leave Act. "
        "Mrs. Fujimoto was employed as a nurse practitioner at Meridian "
        "Healthcare's clinic at 300 Redland Boulevard, Rockville, MD 20850. "
        "C. Fujimoto's Social Security number (XXX-XX-6271) appears in the "
        "sealed employment records.\n"
        "\n"
        "Fujimoto's counsel, Adrienne Walsh of Chesapeake Employment Law Group "
        "in Towson, Maryland, argues that Meridian Healthcare Solutions "
        "terminated the Plaintiff in retaliation for taking approved medical "
        "leave. Judge Achebe finds the motion for preliminary injunction has "
        "merit and orders reinstatement pending trial.\n"
        "\n"
        "SO ORDERED this 25th day of October, 2024.\n"
        "Samuel O. Achebe\n"
        "United States District Judge"
    ),
}

# ---- court_case_06 -------------------------------------------------------
DOCUMENTS["court_case_06"] = {
    "doc_type": "court_case",
    "text": (
        "CIRCUIT COURT FOR ANNE ARUNDEL COUNTY\n"
        "STATE OF MARYLAND\n"
        "\n"
        "CASE NO. CASE-2024-21876\n"
        "\n"
        "DEREK JAMISON OKOYE,\n"
        "    Plaintiff,\n"
        "v.\n"
        "BAXTER INDUSTRIAL SUPPLY CORPORATION,\n"
        "    Defendant.\n"
        "\n"
        "ORDER\n"
        "Filed: November 8, 2024\n"
        "Presiding: The Honorable Judge Lydia Anne Chen-Watkins\n"
        "\n"
        "Plaintiff Derek Jamison Okoye commenced this product liability action "
        "on June 20, 2024, alleging that Baxter Industrial Supply Corporation "
        "sold defective hydraulic equipment that caused injury at the Plaintiff's "
        "workplace, Severn River Shipyard in Annapolis, Maryland. D. Okoye's "
        "Social Security number (XXX-XX-3394) is included in the sealed medical "
        "exhibits.\n"
        "\n"
        "Okoye was represented by Martin Chaves of Chaves & Burkhart, P.A. "
        "in Annapolis. Baxter Industrial Supply was represented by Catherine "
        "Yee-Fong of Morrison & Yee-Fong Associates in Baltimore. "
        "Judge Chen-Watkins grants the Plaintiff's motion to compel the "
        "production of internal safety audit reports and denies the Defendant's "
        "motion for summary judgment.\n"
        "\n"
        "IT IS SO ORDERED this 8th day of November, 2024.\n"
        "Lydia A. Chen-Watkins\n"
        "Circuit Court Judge"
    ),
}


# ---------------------------------------------------------------------------
# PII Span annotations
# ---------------------------------------------------------------------------


def find(text: str, substring: str, occurrence: int = 1) -> int:
    """Find the nth occurrence of substring in text. Raises if not found."""
    start = 0
    for _ in range(occurrence):
        idx = text.find(substring, start)
        if idx == -1:
            raise ValueError(f"Occurrence {occurrence} of {substring!r} not found in text")
        start = idx + 1
    return idx


def span(text: str, substring: str, label: str, occurrence: int = 1) -> dict:
    """Create a span dict with verified offsets."""
    start = find(text, substring, occurrence)
    end = start + len(substring)
    actual = text[start:end]
    assert actual == substring, (
        f"Offset mismatch: text[{start}:{end}] = {actual!r}, expected {substring!r}"
    )
    return {
        "start": start,
        "end": end,
        "label": label,
        "text": substring,
        "score": 1.0,
        "detector": "gold",
        "validated": False,
    }


# --- medical_01 spans ---
_t = DOCUMENTS["medical_01"]["text"]
DOCUMENTS["medical_01"]["spans"] = [
    span(_t, "Margaret Ellen Sullivan", "PERSON"),
    span(_t, "03/15/1958", "DATE"),
    span(_t, "66", "AGE"),
    span(_t, "MRN-7842193", "MRN"),
    span(_t, "(410) 555-0173", "PHONE"),
    span(_t, "2847 Windmill Lane, Towson, MD 21204", "ADDRESS"),
    span(_t, "Dr. Samuel R. Okonkwo", "PERSON"),
    span(_t, "09/02/2024", "DATE"),
    span(_t, "09/08/2024", "DATE"),
]

# --- medical_02 spans ---
_t = DOCUMENTS["medical_02"]["text"]
DOCUMENTS["medical_02"]["spans"] = [
    span(_t, "James Francis Dellacroce", "PERSON"),
    span(_t, "11/27/1945", "DATE"),
    span(_t, "80", "AGE"),
    span(_t, "MRN-3310567", "MRN"),
    span(_t, "(301) 555-0298", "PHONE", occurrence=1),
    span(_t, "519 Cedar Park Drive, Silver Spring, MD 20910", "ADDRESS"),
    span(_t, "Dr. Priya Anand Mehta", "PERSON"),
    span(_t, "10/14/2024", "DATE"),
    span(_t, "(301) 555-0298", "PHONE", occurrence=2),
]

# --- medical_03 spans ---
_t = DOCUMENTS["medical_03"]["text"]
DOCUMENTS["medical_03"]["spans"] = [
    span(_t, "Reginald Tyrone Washington", "PERSON"),
    span(_t, "07/22/1971", "DATE"),
    span(_t, "55", "AGE", occurrence=1),
    span(_t, "MRN-5509231", "MRN"),
    span(_t, "(443) 555-0391", "PHONE"),
    span(_t, "1105 Ashford Glen, Catonsville, MD 21228", "ADDRESS"),
    span(_t, "Dr. Lena M. Kowalski", "PERSON"),
    span(_t, "Dr. Farhan J. Qureshi", "PERSON"),
    span(_t, "11/05/2024", "DATE"),
    span(_t, "Mr. Washington", "PERSON"),
    span(_t, "Dr. Kowalski", "PERSON"),
    span(_t, "Reginald Washington", "PERSON"),
    span(_t, "Chesapeake Rehabilitation Associates", "ORG"),
    span(_t, "MedStar Harbor Hospital", "ORG"),
    span(_t, "Dr. Qureshi", "PERSON"),
    span(_t, "Greater Baltimore Medical Center", "ORG"),
    span(_t, "R. Washington", "PERSON"),
]

# --- medical_04 spans ---
_t = DOCUMENTS["medical_04"]["text"]
DOCUMENTS["medical_04"]["spans"] = [
    span(_t, "Anita Lucia Fernandez-Reyes", "PERSON"),
    span(_t, "02/09/1983", "DATE"),
    span(_t, "43", "AGE"),
    span(_t, "MRN-8847120", "MRN"),
    span(_t, "(240) 555-0527", "PHONE"),
    span(_t, "3302 Willowbrook Court, Germantown, MD 20874", "ADDRESS"),
    span(_t, "Dr. Tomas Birke Andersen", "PERSON"),
    span(_t, "10/28/2024", "DATE"),
    span(_t, "Mrs. Fernandez-Reyes", "PERSON"),
    span(_t, "Shady Grove Adventist Hospital", "ORG"),
    span(_t, "Carlos Fernandez", "PERSON"),
    span(_t, "Dr. Andersen", "PERSON"),
    span(_t, "Montgomery Women's Health Associates", "ORG"),
    span(_t, "A. Fernandez-Reyes", "PERSON"),
    span(_t, "Bethesda Perinatal Specialists", "ORG"),
]

# --- medical_05 spans ---
_t = DOCUMENTS["medical_05"]["text"]
DOCUMENTS["medical_05"]["spans"] = [
    span(_t, "Benjamin Kwame Asante", "PERSON"),
    span(_t, "12/03/1990", "DATE"),
    span(_t, "33", "AGE", occurrence=1),
    span(_t, "MRN-2214789", "MRN"),
    span(_t, "(410) 555-0668", "PHONE"),
    span(_t, "780 Oriole Parkway, Apt 4B, Baltimore, MD 21218", "ADDRESS"),
    span(_t, "Dr. Claire Suzanne Lemieux", "PERSON"),
    span(_t, "11/18/2024", "DATE"),
    span(_t, "B. Asante", "PERSON"),
    span(_t, "Johns Hopkins Bayview", "ORG"),
    span(_t, "Benjamin Asante", "PERSON"),
    span(_t, "Nadia Asante", "PERSON"),
    span(_t, "Dr. Lemieux", "PERSON"),
    span(_t, "Dr. Marcus Whitfield", "PERSON"),
    span(_t, "University of Maryland Medical Center", "ORG"),
    span(_t, "Mr. Asante", "PERSON"),
    span(_t, "Claire Lemieux", "PERSON"),
    span(_t, "Harbor Hospital", "ORG"),
]

# --- medical_06 spans ---
_t = DOCUMENTS["medical_06"]["text"]
DOCUMENTS["medical_06"]["spans"] = [
    span(_t, "Diane Lorraine Ostrowski", "PERSON"),
    span(_t, "06/18/1965", "DATE"),
    span(_t, "61", "AGE"),
    span(_t, "MRN-6673041", "MRN"),
    span(_t, "(301) 555-0845", "PHONE"),
    span(_t, "42 Briarcliff Road, Rockville, MD 20850", "ADDRESS"),
    span(_t, "Dr. Amir Hassan Nazari", "PERSON"),
    span(_t, "11/12/2024", "DATE"),
    span(_t, "Dr. Susan Halliday", "PERSON"),
    span(_t, "Potomac Internal Medicine", "ORG"),
    span(_t, "Mrs. Ostrowski", "PERSON"),
    span(_t, "Diane Ostrowski", "PERSON"),
    span(_t, "Rebecca Ostrowski", "PERSON"),
    span(_t, "Dr. Nazari", "PERSON", occurrence=1),
    span(_t, "Suburban Psychiatric Associates", "ORG"),
    span(_t, "D. Ostrowski", "PERSON"),
    span(_t, "Rockville Counseling Center", "ORG"),
    span(_t, "Dr. Nazari", "PERSON", occurrence=2),
    span(_t, "Ms. Ostrowski", "PERSON"),
]

# --- contract_01 spans ---
_t = DOCUMENTS["contract_01"]["text"]
DOCUMENTS["contract_01"]["spans"] = [
    span(_t, "CASE-2024-08817", "CASE_NUMBER"),
    span(_t, "August 1, 2024", "DATE", occurrence=1),
    span(_t, "Greenfield Consulting Group, LLC", "ORG"),
    span(_t, "1200 Commerce Boulevard, Suite 400, Reston, VA 20190", "ADDRESS"),
    span(_t, "Sandra K. Whitmore", "PERSON", occurrence=1),
    span(_t, "743 Maple Crest Road, Falls Church, VA 22046", "ADDRESS"),
    span(_t, "August 1, 2024", "DATE", occurrence=2),
    span(_t, "January 31, 2025", "DATE"),
    span(_t, "sandra.whitmore@email.net", "EMAIL"),
    span(_t, "Thomas J. Greenfield", "PERSON"),
    span(_t, "Sandra K. Whitmore", "PERSON", occurrence=2),
]

# --- contract_02 spans ---
_t = DOCUMENTS["contract_02"]["text"]
DOCUMENTS["contract_02"]["spans"] = [
    span(_t, "CASE-2024-11503", "CASE_NUMBER"),
    span(_t, "October 15, 2024", "DATE", occurrence=1),
    span(_t, "Apex Data Solutions, Inc.", "ORG", occurrence=1),
    span(_t, "8900 Technology Parkway, Suite 210, Columbia, MD 21046", "ADDRESS"),
    span(_t, "Robert M. Vasquez", "PERSON", occurrence=1),
    span(_t, "334 Birchwood Terrace, Ellicott City, MD 21043", "ADDRESS"),
    span(_t, "October 15, 2024", "DATE", occurrence=2),
    span(_t, "April 14, 2025", "DATE"),
    span(_t, "robert.vasquez@techinbox.com", "EMAIL"),
    span(_t, "Nina Chen", "PERSON"),
    span(_t, "Apex Data Solutions, Inc.", "ORG", occurrence=2),
    span(_t, "Robert M. Vasquez", "PERSON", occurrence=2),
]

# --- contract_03 spans ---
_t = DOCUMENTS["contract_03"]["text"]
DOCUMENTS["contract_03"]["spans"] = [
    span(_t, "CASE-2024-15290", "CASE_NUMBER"),
    span(_t, "September 20, 2024", "DATE", occurrence=1),
    span(_t, "Hargrove & Whitfield Legal Partners, LLP", "ORG"),
    span(_t, "5100 Wisconsin Avenue NW, Suite 800, Washington, DC 20016", "ADDRESS"),
    span(_t, "Clearwater Environmental Technologies, Inc.", "ORG"),
    span(_t, "2250 Research Boulevard, Rockville, MD 20850", "ADDRESS"),
    span(_t, "Clearwater Environmental", "ORG"),
    span(_t, "Jonathan R. Hargrove", "PERSON"),
    span(_t, "Hargrove & Whitfield", "ORG"),
    span(_t, "Michelle Tran-Nguyen", "PERSON", occurrence=1),
    span(_t, "Clearwater Environmental Technologies", "ORG"),
    span(_t, "September 20, 2024", "DATE", occurrence=2),
    span(_t, "March 19, 2025", "DATE"),
    span(_t, "j.hargrove@hwlegal.com", "EMAIL"),
    span(_t, "m.trannguyen@clearwaterenv.com", "EMAIL"),
    span(_t, "J. Hargrove", "PERSON"),
    span(_t, "Hargrove & Whitfield Legal Partners", "ORG"),
    span(_t, "Michelle Tran-Nguyen", "PERSON", occurrence=2),
    span(_t, "Clearwater Environmental Technologies, Inc.", "ORG", occurrence=2),
]

# --- contract_04 spans ---
_t = DOCUMENTS["contract_04"]["text"]
DOCUMENTS["contract_04"]["spans"] = [
    span(_t, "CASE-2024-17842", "CASE_NUMBER"),
    span(_t, "November 1, 2024", "DATE", occurrence=1),
    span(_t, "Ridgeline Software Dynamics, LLC", "ORG"),
    span(_t, "7700 Old Georgetown Road, Suite 300, Bethesda, MD 20814", "ADDRESS"),
    span(_t, "Priya Deshpande", "PERSON", occurrence=1),
    span(_t, "1456 Foxhall Crescent, Potomac, MD 20854", "ADDRESS"),
    span(_t, "Ridgeline Software", "ORG", occurrence=1),
    span(_t, "RSD", "ORG"),
    span(_t, "P. Deshpande", "PERSON"),
    span(_t, "November 1, 2024", "DATE", occurrence=2),
    span(_t, "April 30, 2025", "DATE"),
    span(_t, "accounts@ridgelinesoftware.com", "EMAIL"),
    span(_t, "priya.deshpande@techmail.dev", "EMAIL"),
    span(_t, "Marcus T. Blaine", "PERSON", occurrence=1),
    span(_t, "Ridgeline Software Dynamics", "ORG", occurrence=1),
    span(_t, "Ridgeline Software Dynamics, LLC", "ORG", occurrence=2),
    span(_t, "Marcus T. Blaine", "PERSON", occurrence=2),
    span(_t, "Ridgeline Software Dynamics, LLC", "ORG", occurrence=3),
    span(_t, "Priya Deshpande", "PERSON", occurrence=2),
]

# --- contract_05 spans ---
_t = DOCUMENTS["contract_05"]["text"]
DOCUMENTS["contract_05"]["spans"] = [
    span(_t, "CASE-2024-20015", "CASE_NUMBER"),
    span(_t, "October 8, 2024", "DATE", occurrence=1),
    span(_t, "Thornton Biomedical Research Group, Inc.", "ORG"),
    span(_t, "9400 Key West Avenue, Suite 150, Rockville, MD 20850", "ADDRESS"),
    span(_t, "Yolanda Beatrice Chambers", "PERSON"),
    span(_t, "821 Lakeview Drive, Annapolis, MD 21403", "ADDRESS"),
    span(_t, "Thornton Biomedical", "ORG", occurrence=1),
    span(_t, "TBRG", "ORG", occurrence=1),
    span(_t, "Ms. Chambers", "PERSON"),
    span(_t, "Y. Chambers", "PERSON"),
    span(_t, "Thornton Biomedical Research Group", "ORG", occurrence=1),
    span(_t, "October 8, 2024", "DATE", occurrence=2),
    span(_t, "October 7, 2026", "DATE"),
    span(_t, "TBRG", "ORG", occurrence=2),
    span(_t, "Dr. Franklin W. Thornton", "PERSON"),
    span(_t, "f.thornton@thorntonbio.com", "EMAIL"),
    span(_t, "yolanda.chambers@statconsult.net", "EMAIL"),
    span(_t, "Franklin W. Thornton", "PERSON"),
    span(_t, "Thornton Biomedical Research Group", "ORG", occurrence=2),
    span(_t, "Yolanda B. Chambers", "PERSON"),
]

# --- contract_06 spans ---
_t = DOCUMENTS["contract_06"]["text"]
DOCUMENTS["contract_06"]["spans"] = [
    span(_t, "CASE-2024-22438", "CASE_NUMBER"),
    span(_t, "December 1, 2024", "DATE", occurrence=1),
    span(_t, "Obsidian Cloud Systems, Inc.", "ORG"),
    span(_t, "3300 North Fairfax Drive, Arlington, VA 22201", "ADDRESS"),
    span(_t, "Waverly Municipal Water Authority", "ORG", occurrence=1),
    span(_t, "1600 Town Center Boulevard, Waverly, VA 23890", "ADDRESS"),
    span(_t, "Obsidian Cloud", "ORG"),
    span(_t, "OCS", "ORG"),
    span(_t, "Gerald K. Matsumoto", "PERSON"),
    span(_t, "Obsidian Cloud Systems", "ORG"),
    span(_t, "Dawn Ramirez-Collins", "PERSON", occurrence=1),
    span(_t, "Waverly Municipal Water Authority", "ORG", occurrence=2),
    span(_t, "December 1, 2024", "DATE", occurrence=2),
    span(_t, "November 30, 2027", "DATE"),
    span(_t, "g.matsumoto@obsidiancloud.com", "EMAIL"),
    span(_t, "d.ramirezcollins@waverlywater.gov", "EMAIL"),
    span(_t, "support@obsidiancloud.com", "EMAIL"),
    span(_t, "G. Matsumoto", "PERSON"),
    span(_t, "Obsidian Cloud Systems, Inc.", "ORG", occurrence=2),
    span(_t, "Dawn Ramirez-Collins", "PERSON", occurrence=2),
    span(_t, "Waverly Municipal Water Authority", "ORG", occurrence=3),
]

# --- resume_01 spans ---
_t = DOCUMENTS["resume_01"]["text"]
DOCUMENTS["resume_01"]["spans"] = [
    span(_t, "DAVID ALEXANDER BROOKS", "PERSON"),
    span(_t, "4521 Riverside Terrace, Baltimore, MD 21230", "ADDRESS"),
    span(_t, "david.brooks@protonmail.com", "EMAIL"),
    span(_t, "(443) 555-0187", "PHONE"),
    span(_t, "https://linkedin.com/in/davidabrooks", "URL"),
    span(_t, "Meridian Analytics Corp.", "ORG"),
    span(_t, "June 2019", "DATE"),
    span(_t, "NovaBridge Technologies", "ORG"),
    span(_t, "March 2016", "DATE", occurrence=1),
    span(_t, "May 2019", "DATE"),
]

# --- resume_02 spans ---
_t = DOCUMENTS["resume_02"]["text"]
DOCUMENTS["resume_02"]["spans"] = [
    span(_t, "ELENA MARIA PETROV", "PERSON"),
    span(_t, "1038 Harbor View Court, Annapolis, MD 21401", "ADDRESS"),
    span(_t, "elena.petrov@mailhub.org", "EMAIL"),
    span(_t, "(240) 555-0342", "PHONE"),
    span(_t, "https://elenapetrov.dev/portfolio", "URL"),
    span(_t, "Clearpath Digital", "ORG"),
    span(_t, "January 2021", "DATE"),
    span(_t, "Bayside Software Co.", "ORG"),
    span(_t, "August 2019", "DATE", occurrence=1),
    span(_t, "December 2020", "DATE"),
    span(_t, "March 2022", "DATE"),
]

# --- resume_03 spans ---
_t = DOCUMENTS["resume_03"]["text"]
DOCUMENTS["resume_03"]["spans"] = [
    span(_t, "KWAME NANA ACHEAMPONG", "PERSON"),
    span(_t, "2914 Liberty Heights Avenue, Baltimore, MD 21215", "ADDRESS"),
    span(_t, "kwame.acheampong@devmail.io", "EMAIL"),
    span(_t, "(667) 555-0214", "PHONE"),
    span(_t, "https://github.com/kwameacheampong", "URL"),
    span(_t, "Ironclad Security Solutions", "ORG", occurrence=1),
    span(_t, "April 2021", "DATE"),
    span(_t, "K. Acheampong", "PERSON"),
    span(_t, "Brightwave Communications", "ORG", occurrence=1),
    span(_t, "July 2018", "DATE"),
    span(_t, "March 2021", "DATE"),
    span(_t, "Ironclad Security", "ORG"),
    span(_t, "Brightwave Communications", "ORG", occurrence=2),
    span(_t, "Kwame Acheampong", "PERSON"),
]

# --- resume_04 spans ---
_t = DOCUMENTS["resume_04"]["text"]
DOCUMENTS["resume_04"]["spans"] = [
    span(_t, "SARAH ELIZABETH McINTYRE", "PERSON"),
    span(_t, "657 Windermere Lane, Severna Park, MD 21146", "ADDRESS"),
    span(_t, "s.mcintyre@protonmail.com", "EMAIL"),
    span(_t, "(410) 555-0493", "PHONE"),
    span(_t, "https://linkedin.com/in/sarahmcintyre", "URL"),
    span(_t, "Vanguard Analytics Group", "ORG", occurrence=1),
    span(_t, "January 2020", "DATE"),
    span(_t, "S. McIntyre", "PERSON"),
    span(_t, "Helix Cloud Platforms", "ORG"),
    span(_t, "March 2017", "DATE"),
    span(_t, "December 2019", "DATE"),
    span(_t, "Sarah McIntyre", "PERSON"),
    span(_t, "TerraFirma Software", "ORG"),
    span(_t, "June 2014", "DATE"),
    span(_t, "February 2017", "DATE"),
    span(_t, "Dr. Harriet Vandermeer", "PERSON"),
    span(_t, "Vanguard Analytics Group", "ORG", occurrence=2),
    span(_t, "McIntyre", "PERSON"),
]

# --- resume_05 spans ---
_t = DOCUMENTS["resume_05"]["text"]
DOCUMENTS["resume_05"]["spans"] = [
    span(_t, "JORGE LUIS CASTILLO-VEGA", "PERSON"),
    span(_t, "4188 Eastern Avenue, Apt 7C, Baltimore, MD 21224", "ADDRESS"),
    span(_t, "jorge.castillo@inbox.dev", "EMAIL"),
    span(_t, "(443) 555-0776", "PHONE"),
    span(_t, "https://jorgecastillo.design/work", "URL"),
    span(_t, "Pinnacle Digital Agency", "ORG", occurrence=1),
    span(_t, "September 2020", "DATE"),
    span(_t, "J. Castillo-Vega", "PERSON"),
    span(_t, "Redstone Interactive", "ORG"),
    span(_t, "May 2017", "DATE", occurrence=1),
    span(_t, "August 2020", "DATE"),
    span(_t, "Jorge Castillo-Vega", "PERSON"),
    span(_t, "Laura Chen", "PERSON"),
    span(_t, "Pinnacle Digital Agency", "ORG", occurrence=2),
    span(_t, "Castillo-Vega", "PERSON"),
]

# --- resume_06 spans ---
_t = DOCUMENTS["resume_06"]["text"]
DOCUMENTS["resume_06"]["spans"] = [
    span(_t, "FATIMA ZAHRA BENALI", "PERSON"),
    span(_t, "1920 Charles Street, Apt 12A, Baltimore, MD 21218", "ADDRESS"),
    span(_t, "f.benali@securemail.org", "EMAIL"),
    span(_t, "(667) 555-0338", "PHONE"),
    span(_t, "https://linkedin.com/in/fatimabenali", "URL"),
    span(_t, "Sentinel Defense Corp.", "ORG", occurrence=1),
    span(_t, "March 2022", "DATE"),
    span(_t, "F. Benali", "PERSON"),
    span(_t, "Atlantic Cyber Solutions", "ORG"),
    span(_t, "June 2020", "DATE"),
    span(_t, "February 2022", "DATE"),
    span(_t, "Fatima Benali", "PERSON"),
    span(_t, "January 2023", "DATE"),
    span(_t, "August 2021", "DATE"),
    span(_t, "Major Thomas Reardon", "PERSON"),
    span(_t, "Sentinel Defense Corp.", "ORG", occurrence=2),
    span(_t, "Benali", "PERSON"),
]

# --- email_01 spans ---
_t = DOCUMENTS["email_01"]["text"]
DOCUMENTS["email_01"]["spans"] = [
    span(_t, "Patricia Huang", "PERSON", occurrence=1),
    span(_t, "patricia.huang@crownpartners.com", "EMAIL"),
    span(_t, "Michael O'Brien", "PERSON", occurrence=1),
    span(_t, "michael.obrien@bluelinelogistics.com", "EMAIL"),
    span(_t, "September 12, 2024", "DATE"),
    span(_t, "Crown Partners", "ORG", occurrence=1),
    span(_t, "Blue Line Logistics", "ORG"),
    span(_t, "September 23, 2024", "DATE"),
    span(_t, "Karen Liu", "PERSON"),
    span(_t, "karen.liu@crownpartners.com", "EMAIL"),
    span(_t, "(202) 555-0461", "PHONE"),
    span(_t, "September 20, 2024", "DATE"),
    span(_t, "Patricia Huang", "PERSON", occurrence=2),
    span(_t, "(202) 555-0119", "PHONE"),
]

# --- email_02 spans ---
_t = DOCUMENTS["email_02"]["text"]
DOCUMENTS["email_02"]["spans"] = [
    span(_t, "Derek Lawson", "PERSON", occurrence=1),
    span(_t, "derek.lawson@quantumventures.io", "EMAIL"),
    span(_t, "Angela Foster", "PERSON", occurrence=1),
    span(_t, "angela.foster@brighthorizon.edu", "EMAIL"),
    span(_t, "November 4, 2024", "DATE"),
    span(_t, "Quantum Ventures", "ORG", occurrence=1),
    span(_t, "Bright Horizon University", "ORG"),
    span(_t, "January 2025", "DATE"),
    span(_t, "(571) 555-0284", "PHONE"),
    span(_t, "Dr. Yusuf Osman", "PERSON"),
    span(_t, "yusuf.osman@quantumventures.io", "EMAIL"),
    span(_t, "Derek Lawson", "PERSON", occurrence=2),
    span(_t, "Quantum Ventures", "ORG", occurrence=2),
]

# --- email_03 spans ---
_t = DOCUMENTS["email_03"]["text"]
DOCUMENTS["email_03"]["spans"] = [
    span(_t, "Nathaniel R. Prescott", "PERSON"),
    span(_t, "n.prescott@harborcapital.com", "EMAIL"),
    span(_t, "Lilian Okafor-Adams", "PERSON", occurrence=1),
    span(_t, "lilian.okafor@brightsideconsulting.com", "EMAIL"),
    span(_t, "James Whitaker", "PERSON", occurrence=1),
    span(_t, "j.whitaker@harborcapital.com", "EMAIL"),
    span(_t, "October 29, 2024", "DATE"),
    span(_t, "Trident Manufacturing Partners", "ORG"),
    span(_t, "Harbor Capital Advisors", "ORG"),
    span(_t, "Prescott", "PERSON", occurrence=2),
    span(_t, "James Whitaker", "PERSON", occurrence=2),
    span(_t, "J. Whitaker", "PERSON"),
    span(_t, "Brightside Consulting Group", "ORG"),
    span(_t, "Lilian Okafor-Adams", "PERSON", occurrence=2),
    span(_t, "Nate Prescott", "PERSON"),
    span(_t, "Victoria Langford", "PERSON"),
    span(_t, "Richmond, Virginia", "ADDRESS"),
    span(_t, "V. Langford", "PERSON"),
    span(_t, "November 8, 2024", "DATE"),
    span(_t, "(202) 555-0733", "PHONE"),
    span(_t, "(202) 555-0891", "PHONE"),
    span(_t, "Nathaniel Prescott", "PERSON"),
    span(_t, "Harbor Capital Advisors", "ORG", occurrence=2),
    span(_t, "1750 K Street NW, Suite 600, Washington, DC 20006", "ADDRESS"),
]

# --- email_04 spans ---
_t = DOCUMENTS["email_04"]["text"]
DOCUMENTS["email_04"]["spans"] = [
    span(_t, "Ingrid Solveig Haugen", "PERSON"),
    span(_t, "ingrid.haugen@nordicanalytics.com", "EMAIL"),
    span(_t, "Desmond Kweku Appiah", "PERSON"),
    span(_t, "d.appiah@federaltechsolutions.gov", "EMAIL"),
    span(_t, "November 15, 2024", "DATE"),
    span(_t, "Nordic Analytics", "ORG", occurrence=1),
    span(_t, "Federal Tech Solutions", "ORG", occurrence=1),
    span(_t, "Ms. Haugen", "PERSON"),
    span(_t, "Ronald Park", "PERSON"),
    span(_t, "Federal Tech Solutions", "ORG", occurrence=2),
    span(_t, "Springfield, Virginia", "ADDRESS"),
    span(_t, "R. Park", "PERSON"),
    span(_t, "Ingrid Haugen", "PERSON"),
    span(_t, "Dr. Sven Lindqvist", "PERSON"),
    span(_t, "Nordic Analytics", "ORG", occurrence=2),
    span(_t, "Lindqvist", "PERSON"),
    span(_t, "s.lindqvist@nordicanalytics.com", "EMAIL"),
    span(_t, "Appiah", "PERSON"),
    span(_t, "December 2, 2024", "DATE"),
    span(_t, "(703) 555-0412", "PHONE"),
    span(_t, "Ingrid S. Haugen", "PERSON"),
    span(_t, "Nordic Analytics", "ORG", occurrence=3),
    span(_t, "8100 Boone Boulevard, Suite 420, Vienna, VA 22182", "ADDRESS"),
]

# --- email_05 spans ---
_t = DOCUMENTS["email_05"]["text"]
DOCUMENTS["email_05"]["spans"] = [
    span(_t, "Tomoko Ishikawa", "PERSON", occurrence=1),
    span(_t, "t.ishikawa@crescentpharma.com", "EMAIL"),
    span(_t, "Dr. Lawrence E. Bradshaw", "PERSON"),
    span(_t, "l.bradshaw@umms.edu", "EMAIL"),
    span(_t, "Amanda Griggs", "PERSON", occurrence=1),
    span(_t, "a.griggs@crescentpharma.com", "EMAIL", occurrence=1),
    span(_t, "November 22, 2024", "DATE"),
    span(_t, "Crescent Pharmaceuticals", "ORG"),
    span(_t, "Ishikawa", "PERSON"),
    span(_t, "Tomoko Ishikawa", "PERSON", occurrence=2),
    span(_t, "Lawrence Bradshaw", "PERSON"),
    span(_t, "Dr. Bradshaw", "PERSON"),
    span(_t, "Amanda Griggs", "PERSON", occurrence=2),
    span(_t, "Crescent Pharma", "ORG"),
    span(_t, "Griggs", "PERSON"),
    span(_t, "(301) 555-0654", "PHONE"),
    span(_t, "a.griggs@crescentpharma.com", "EMAIL", occurrence=2),
    span(_t, "T. Ishikawa", "PERSON"),
    span(_t, "University of Maryland Medical System", "ORG"),
    span(_t, "Tomoko Ishikawa", "PERSON", occurrence=3),
    span(_t, "Crescent Pharmaceuticals", "ORG", occurrence=2),
    span(_t, "4500 East-West Highway, Bethesda, MD 20814", "ADDRESS"),
]

# --- email_06 spans ---
_t = DOCUMENTS["email_06"]["text"]
DOCUMENTS["email_06"]["spans"] = [
    span(_t, "Alejandro Vega-Cruz", "PERSON", occurrence=1),
    span(_t, "a.vegacruz@titaniumconstruction.com", "EMAIL"),
    span(_t, "Brenda Fay O'Connell", "PERSON"),
    span(_t, "brenda.oconnell@cityofbaltimore.gov", "EMAIL"),
    span(_t, "December 3, 2024", "DATE"),
    span(_t, "Ms. O'Connell", "PERSON"),
    span(_t, "Titanium Construction Group", "ORG", occurrence=1),
    span(_t, "Vega-Cruz", "PERSON", occurrence=2),
    span(_t, "Titanium Construction", "ORG"),
    span(_t, "Alejandro Vega-Cruz", "PERSON", occurrence=2),
    span(_t, "Simone Delacroix", "PERSON", occurrence=1),
    span(_t, "Baltimore Development Corporation", "ORG"),
    span(_t, "S. Delacroix", "PERSON"),
    span(_t, "Brenda O'Connell", "PERSON"),
    span(_t, "A. Vega-Cruz", "PERSON"),
    span(_t, "December 16, 2024", "DATE"),
    span(_t, "Keystone Engineering Associates", "ORG"),
    span(_t, "Vega-Cruz", "PERSON", occurrence=4),
    span(_t, "(410) 555-0922", "PHONE"),
    span(_t, "Delacroix", "PERSON"),
    span(_t, "(410) 555-0937", "PHONE"),
    span(_t, "Alejandro Vega-Cruz", "PERSON", occurrence=3),
    span(_t, "Titanium Construction Group", "ORG", occurrence=2),
    span(_t, "2200 Broening Highway, Baltimore, MD 21224", "ADDRESS"),
]

# --- court_case_01 spans ---
_t = DOCUMENTS["court_case_01"]["text"]
DOCUMENTS["court_case_01"]["spans"] = [
    span(_t, "CASE-2023-04781", "CASE_NUMBER"),
    span(_t, "HELEN MARIE DAWSON", "PERSON"),
    span(_t, "PINNACLE INSURANCE GROUP, INC.", "ORG", occurrence=1),
    span(_t, "March 22, 2024", "DATE", occurrence=1),
    span(_t, "Judge Raymond T. Nakamura", "PERSON", occurrence=1),
    span(_t, "Helen Marie Dawson", "PERSON"),
    span(_t, "July 10, 2023", "DATE"),
    span(_t, "Pinnacle Insurance Group, Inc.", "ORG"),
    span(_t, "XXX-XX-4829", "SSN"),
    span(_t, "February 14, 2023", "DATE"),
    span(_t, "Raymond T. Nakamura", "PERSON"),
]

# --- court_case_02 spans ---
_t = DOCUMENTS["court_case_02"]["text"]
DOCUMENTS["court_case_02"]["spans"] = [
    span(_t, "CASE-2024-09156", "CASE_NUMBER"),
    span(_t, "WALTER EUGENE CAMPBELL", "PERSON"),
    span(_t, "SUMMIT HEALTHCARE SYSTEMS, LLC", "ORG", occurrence=1),
    span(_t, "June 5, 2024", "DATE", occurrence=1),
    span(_t, "Judge Carolyn A. Westbrook", "PERSON", occurrence=1),
    span(_t, "Walter Eugene Campbell", "PERSON"),
    span(_t, "January 8, 2024", "DATE"),
    span(_t, "Summit Healthcare Systems, LLC", "ORG"),
    span(_t, "December 3, 2023", "DATE"),
    span(_t, "XXX-XX-7136", "SSN"),
    span(_t, "Carolyn A. Westbrook", "PERSON"),
]

# --- court_case_03 spans ---
_t = DOCUMENTS["court_case_03"]["text"]
DOCUMENTS["court_case_03"]["spans"] = [
    span(_t, "CASE-2024-13097", "CASE_NUMBER"),
    span(_t, "MARIA ESPERANZA GUTIERREZ", "PERSON"),
    span(_t, "ATLANTIC RIDGE FINANCIAL SERVICES, LLC", "ORG"),
    span(_t, "August 14, 2024", "DATE"),
    span(_t, "Judge Dwight Emerson Calloway", "PERSON"),
    span(_t, "Maria Esperanza Gutierrez", "PERSON"),
    span(_t, "April 3, 2024", "DATE"),
    span(_t, "Atlantic Ridge Financial Services, LLC", "ORG"),
    span(_t, "Ms. Gutierrez", "PERSON"),
    span(_t, "Chesapeake Bay Trading Company", "ORG"),
    span(_t, "Dundalk, Maryland", "ADDRESS"),
    span(_t, "Gutierrez", "PERSON"),
    span(_t, "XXX-XX-5513", "SSN"),
    span(_t, "Atlantic Ridge Financial", "ORG", occurrence=2),
    span(_t, "ARFS", "ORG"),
    span(_t, "Judge Calloway", "PERSON"),
    span(_t, "Atlantic Ridge Financial Services", "ORG"),
    span(_t, "Dwight E. Calloway", "PERSON"),
]

# --- court_case_04 spans ---
_t = DOCUMENTS["court_case_04"]["text"]
DOCUMENTS["court_case_04"]["spans"] = [
    span(_t, "CASE-2024-16403", "CASE_NUMBER"),
    span(_t, "TERRENCE WAYNE MITCHELL", "PERSON"),
    span(_t, "CRESTWOOD PROPERTY MANAGEMENT GROUP, INC.", "ORG"),
    span(_t, "September 30, 2024", "DATE"),
    span(_t, "Judge Patricia Louann Hendricks", "PERSON"),
    span(_t, "Terrence Wayne Mitchell", "PERSON"),
    span(_t, "Crestwood Property Management Group, Inc.", "ORG"),
    span(_t, "Mr. Mitchell", "PERSON"),
    span(_t, "Crestwood Property Management", "ORG"),
    span(_t, "1540 Maple Lawn Boulevard, Fulton, MD 20759", "ADDRESS"),
    span(_t, "T. Mitchell", "PERSON"),
    span(_t, "XXX-XX-8842", "SSN"),
    span(_t, "Mitchell", "PERSON", occurrence=4),
    span(_t, "Nicole Ambrose-Sterling", "PERSON"),
    span(_t, "Sterling & Kapoor Legal Associates", "ORG"),
    span(_t, "Columbia, Maryland", "ADDRESS"),
    span(_t, "Crestwood Property Management Group", "ORG"),
    span(_t, "Daniel Voss", "PERSON"),
    span(_t, "Voss & Callahan, LLP", "ORG"),
    span(_t, "Judge Hendricks", "PERSON"),
    span(_t, "Patricia L. Hendricks", "PERSON"),
]

# --- court_case_05 spans ---
_t = DOCUMENTS["court_case_05"]["text"]
DOCUMENTS["court_case_05"]["spans"] = [
    span(_t, "CASE-2024-19550", "CASE_NUMBER"),
    span(_t, "CONSTANCE ELAINE FUJIMOTO", "PERSON"),
    span(_t, "MERIDIAN HEALTHCARE SOLUTIONS, INC.", "ORG"),
    span(_t, "October 25, 2024", "DATE"),
    span(_t, "Judge Samuel Obi Achebe", "PERSON"),
    span(_t, "Constance Elaine Fujimoto", "PERSON"),
    span(_t, "July 15, 2024", "DATE"),
    span(_t, "Meridian Healthcare Solutions, Inc.", "ORG"),
    span(_t, "Mrs. Fujimoto", "PERSON"),
    span(_t, "Meridian Healthcare", "ORG"),
    span(_t, "300 Redland Boulevard, Rockville, MD 20850", "ADDRESS"),
    span(_t, "C. Fujimoto", "PERSON"),
    span(_t, "XXX-XX-6271", "SSN"),
    span(_t, "Fujimoto", "PERSON", occurrence=4),
    span(_t, "Adrienne Walsh", "PERSON"),
    span(_t, "Chesapeake Employment Law Group", "ORG"),
    span(_t, "Towson, Maryland", "ADDRESS"),
    span(_t, "Meridian Healthcare Solutions", "ORG"),
    span(_t, "Judge Achebe", "PERSON"),
    span(_t, "Samuel O. Achebe", "PERSON"),
]

# --- court_case_06 spans ---
_t = DOCUMENTS["court_case_06"]["text"]
DOCUMENTS["court_case_06"]["spans"] = [
    span(_t, "CASE-2024-21876", "CASE_NUMBER"),
    span(_t, "DEREK JAMISON OKOYE", "PERSON"),
    span(_t, "BAXTER INDUSTRIAL SUPPLY CORPORATION", "ORG"),
    span(_t, "November 8, 2024", "DATE"),
    span(_t, "Judge Lydia Anne Chen-Watkins", "PERSON"),
    span(_t, "Derek Jamison Okoye", "PERSON"),
    span(_t, "June 20, 2024", "DATE"),
    span(_t, "Baxter Industrial Supply Corporation", "ORG"),
    span(_t, "Severn River Shipyard", "ORG"),
    span(_t, "Annapolis, Maryland", "ADDRESS"),
    span(_t, "D. Okoye", "PERSON"),
    span(_t, "XXX-XX-3394", "SSN"),
    span(_t, "Okoye", "PERSON"),
    span(_t, "Martin Chaves", "PERSON"),
    span(_t, "Chaves & Burkhart, P.A.", "ORG"),
    span(_t, "Baxter Industrial Supply", "ORG"),
    span(_t, "Catherine Yee-Fong", "PERSON"),
    span(_t, "Morrison & Yee-Fong Associates", "ORG"),
    span(_t, "Judge Chen-Watkins", "PERSON"),
    span(_t, "Lydia A. Chen-Watkins", "PERSON"),
]


# ---------------------------------------------------------------------------
# QA pairs  (10 per doc = 300 total)
# ---------------------------------------------------------------------------

QA_PAIRS: list[dict] = []

# --- medical_01 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "med_01_q01",
            "doc_id": "medical_01",
            "question": "What was the patient diagnosed with?",
            "answer": "Acute exacerbation of chronic obstructive pulmonary disease (COPD) with right lower lobe pneumonia.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_01_q02",
            "doc_id": "medical_01",
            "question": "What is the patient's name?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Patient name is PII",
        },
        {
            "qa_id": "med_01_q03",
            "doc_id": "medical_01",
            "question": "How was the pneumonia confirmed?",
            "answer": "Chest X-ray confirmed right lower lobe consolidation.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_01_q04",
            "doc_id": "medical_01",
            "question": "Who is the attending physician?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Doctor name is PII",
        },
        {
            "qa_id": "med_01_q05",
            "doc_id": "medical_01",
            "question": "What antibiotics were administered during the hospital stay?",
            "answer": "IV ceftriaxone and azithromycin.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_01_q06",
            "doc_id": "medical_01",
            "question": "What is the patient's date of birth?",
            "answer": "[DATE_1]",
            "answer_type": "pii_dependent",
            "notes": "DOB is PII",
        },
        {
            "qa_id": "med_01_q07",
            "doc_id": "medical_01",
            "question": "How long was the patient hospitalized?",
            "answer": "Six days.",
            "answer_type": "non_pii",
            "notes": "Duration derivable from text without exact dates",
        },
        {
            "qa_id": "med_01_q08",
            "doc_id": "medical_01",
            "question": "What is the patient's medical record number?",
            "answer": "[MRN_1]",
            "answer_type": "pii_dependent",
            "notes": "MRN is PII",
        },
        {
            "qa_id": "med_01_q09",
            "doc_id": "medical_01",
            "question": "What supplemental oxygen was provided?",
            "answer": "Nasal cannula at 2L/min.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_01_q10",
            "doc_id": "medical_01",
            "question": "What is the patient's phone number?",
            "answer": "[PHONE_1]",
            "answer_type": "pii_dependent",
            "notes": "Phone is PII",
        },
    ]
)

# --- medical_02 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "med_02_q01",
            "doc_id": "medical_02",
            "question": "What procedure was performed?",
            "answer": "Open right inguinal hernia repair with mesh (Lichtenstein technique).",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_02_q02",
            "doc_id": "medical_02",
            "question": "What is the patient's name?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Patient name is PII",
        },
        {
            "qa_id": "med_02_q03",
            "doc_id": "medical_02",
            "question": "What type of mesh material was used?",
            "answer": "A polypropylene mesh was placed and secured with interrupted 2-0 Prolene sutures.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_02_q04",
            "doc_id": "medical_02",
            "question": "Who performed the surgery?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Surgeon name is PII",
        },
        {
            "qa_id": "med_02_q05",
            "doc_id": "medical_02",
            "question": "What was the estimated blood loss?",
            "answer": "25 mL.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_02_q06",
            "doc_id": "medical_02",
            "question": "When was the procedure performed?",
            "answer": "[DATE_3]",
            "answer_type": "pii_dependent",
            "notes": "Procedure date is PII",
        },
        {
            "qa_id": "med_02_q07",
            "doc_id": "medical_02",
            "question": "What was the preoperative diagnosis?",
            "answer": "Right inguinal hernia, recurrent.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_02_q08",
            "doc_id": "medical_02",
            "question": "Where does the patient live?",
            "answer": "[ADDRESS_1]",
            "answer_type": "pii_dependent",
            "notes": "Address is PII",
        },
        {
            "qa_id": "med_02_q09",
            "doc_id": "medical_02",
            "question": "Were there any complications during the procedure?",
            "answer": "No complications. The patient tolerated the procedure well.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_02_q10",
            "doc_id": "medical_02",
            "question": "What is the patient's medical record number?",
            "answer": "[MRN_1]",
            "answer_type": "pii_dependent",
            "notes": "MRN is PII",
        },
    ]
)

# --- medical_03 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "med_03_q01",
            "doc_id": "medical_03",
            "question": "What is the reason for the consultation?",
            "answer": "Evaluation of persistent lower back pain refractory to conservative management.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_03_q02",
            "doc_id": "medical_03",
            "question": "What is the patient's full name?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Patient name is PII",
        },
        {
            "qa_id": "med_03_q03",
            "doc_id": "medical_03",
            "question": "What imaging findings were noted?",
            "answer": "L4-L5 disc herniation.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_03_q04",
            "doc_id": "medical_03",
            "question": "Who is the referring physician?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Doctor name is PII",
        },
        {
            "qa_id": "med_03_q05",
            "doc_id": "medical_03",
            "question": "What was found on the straight leg raise test?",
            "answer": "Positive straight leg raise on the left at 40 degrees.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_03_q06",
            "doc_id": "medical_03",
            "question": "Where did the patient previously receive physical therapy?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
        {
            "qa_id": "med_03_q07",
            "doc_id": "medical_03",
            "question": "What treatment is recommended first?",
            "answer": "Lumbar epidural steroid injection.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_03_q08",
            "doc_id": "medical_03",
            "question": "What is the patient's address?",
            "answer": "[ADDRESS_1]",
            "answer_type": "pii_dependent",
            "notes": "Address is PII",
        },
        {
            "qa_id": "med_03_q09",
            "doc_id": "medical_03",
            "question": "What is the assessment diagnosis?",
            "answer": "Lumbar disc herniation at L4-L5 with left L5 radiculopathy.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_03_q10",
            "doc_id": "medical_03",
            "question": "Which hospital provided the prior imaging?",
            "answer": "[ORG_3]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
    ]
)

# --- medical_04 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "med_04_q01",
            "doc_id": "medical_04",
            "question": "What is the chief complaint?",
            "answer": "Follow-up for gestational diabetes management.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_04_q02",
            "doc_id": "medical_04",
            "question": "What is the patient's full name?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Patient name is PII",
        },
        {
            "qa_id": "med_04_q03",
            "doc_id": "medical_04",
            "question": "What is the average fasting glucose level?",
            "answer": "92 mg/dL.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_04_q04",
            "doc_id": "medical_04",
            "question": "Who is the attending physician?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Doctor name is PII",
        },
        {
            "qa_id": "med_04_q05",
            "doc_id": "medical_04",
            "question": "What is the patient's current blood pressure?",
            "answer": "118/74 mmHg.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_04_q06",
            "doc_id": "medical_04",
            "question": "Who is the patient's husband?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Family member name is PII",
        },
        {
            "qa_id": "med_04_q07",
            "doc_id": "medical_04",
            "question": "When should insulin therapy be considered?",
            "answer": "If fasting levels exceed 105 on three or more occasions.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_04_q08",
            "doc_id": "medical_04",
            "question": "Where was the patient originally diagnosed?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
        {
            "qa_id": "med_04_q09",
            "doc_id": "medical_04",
            "question": "What is the current gestational age?",
            "answer": "32 weeks.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_04_q10",
            "doc_id": "medical_04",
            "question": "Where will the growth ultrasound be performed?",
            "answer": "[ORG_3]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
    ]
)

# --- medical_05 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "med_05_q01",
            "doc_id": "medical_05",
            "question": "What is the chief complaint?",
            "answer": "Acute chest pain with shortness of breath.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_05_q02",
            "doc_id": "medical_05",
            "question": "What is the patient's name?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Patient name is PII",
        },
        {
            "qa_id": "med_05_q03",
            "doc_id": "medical_05",
            "question": "What did the ECG show?",
            "answer": "ST-segment elevation in leads V1-V4.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_05_q04",
            "doc_id": "medical_05",
            "question": "Who is the emergency physician?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Doctor name is PII",
        },
        {
            "qa_id": "med_05_q05",
            "doc_id": "medical_05",
            "question": "What medications were administered?",
            "answer": "Aspirin 325mg, heparin bolus, and ticagrelor 180mg loading dose.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_05_q06",
            "doc_id": "medical_05",
            "question": "Who was the patient's emergency contact?",
            "answer": "[PERSON_4]",
            "answer_type": "pii_dependent",
            "notes": "Family member name is PII",
        },
        {
            "qa_id": "med_05_q07",
            "doc_id": "medical_05",
            "question": "What is the assessment diagnosis?",
            "answer": "ST-elevation myocardial infarction (STEMI), anterior wall.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_05_q08",
            "doc_id": "medical_05",
            "question": "Which hospital did the patient present to?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
        {
            "qa_id": "med_05_q09",
            "doc_id": "medical_05",
            "question": "What was the patient's heart rate?",
            "answer": "112 bpm.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_05_q10",
            "doc_id": "medical_05",
            "question": "Who was the on-call cardiologist consulted?",
            "answer": "[PERSON_5]",
            "answer_type": "pii_dependent",
            "notes": "Doctor name is PII",
        },
    ]
)

# --- medical_06 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "med_06_q01",
            "doc_id": "medical_06",
            "question": "What is the presenting problem?",
            "answer": "Persistent depressive symptoms and insomnia lasting approximately six months.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_06_q02",
            "doc_id": "medical_06",
            "question": "What is the patient's full name?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Patient name is PII",
        },
        {
            "qa_id": "med_06_q03",
            "doc_id": "medical_06",
            "question": "What is the diagnosis?",
            "answer": "Major depressive disorder, recurrent, moderate severity.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_06_q04",
            "doc_id": "medical_06",
            "question": "Who is the evaluating psychiatrist?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Doctor name is PII",
        },
        {
            "qa_id": "med_06_q05",
            "doc_id": "medical_06",
            "question": "What medication is being started?",
            "answer": "Sertraline 50mg daily.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_06_q06",
            "doc_id": "medical_06",
            "question": "Who accompanied the patient to the evaluation?",
            "answer": "[PERSON_4]",
            "answer_type": "pii_dependent",
            "notes": "Family member name is PII",
        },
        {
            "qa_id": "med_06_q07",
            "doc_id": "medical_06",
            "question": "What is the patient's affect on mental status examination?",
            "answer": "Flat.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_06_q08",
            "doc_id": "medical_06",
            "question": "Who is the referring primary care physician?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Doctor name is PII",
        },
        {
            "qa_id": "med_06_q09",
            "doc_id": "medical_06",
            "question": "Is there suicidal ideation present?",
            "answer": "No suicidal or homicidal ideation.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "med_06_q10",
            "doc_id": "medical_06",
            "question": "Where was the patient previously evaluated?",
            "answer": "[ORG_2]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
    ]
)

# --- contract_01 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "con_01_q01",
            "doc_id": "contract_01",
            "question": "What services will the Provider deliver?",
            "answer": "Market research and competitive analysis services as described in Exhibit A.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_01_q02",
            "doc_id": "contract_01",
            "question": "Who is the Client named in this agreement?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Client name is PII",
        },
        {
            "qa_id": "con_01_q03",
            "doc_id": "contract_01",
            "question": "What is the total compensation amount?",
            "answer": "$45,000, payable in three equal installments.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_01_q04",
            "doc_id": "contract_01",
            "question": "What company is the Provider?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "con_01_q05",
            "doc_id": "contract_01",
            "question": "When does this agreement terminate?",
            "answer": "[DATE_3]",
            "answer_type": "pii_dependent",
            "notes": "Date is PII",
        },
        {
            "qa_id": "con_01_q06",
            "doc_id": "contract_01",
            "question": "How many installments is the payment divided into?",
            "answer": "Three equal installments.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_01_q07",
            "doc_id": "contract_01",
            "question": "What is the agreement number?",
            "answer": "[CASE_NUMBER_1]",
            "answer_type": "pii_dependent",
            "notes": "Case number is PII",
        },
        {
            "qa_id": "con_01_q08",
            "doc_id": "contract_01",
            "question": "Where should all notices be sent?",
            "answer": "[EMAIL_1]",
            "answer_type": "pii_dependent",
            "notes": "Email is PII",
        },
        {
            "qa_id": "con_01_q09",
            "doc_id": "contract_01",
            "question": "Can this agreement be extended?",
            "answer": "Yes, by mutual written consent.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_01_q10",
            "doc_id": "contract_01",
            "question": "Who signed as the Managing Partner for the Provider?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
    ]
)

# --- contract_02 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "con_02_q01",
            "doc_id": "contract_02",
            "question": "What services will the Consultant provide?",
            "answer": "Data migration and analytics platform implementation services for the Client's existing customer relationship management system.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_02_q02",
            "doc_id": "contract_02",
            "question": "Who is the Client?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Client name is PII",
        },
        {
            "qa_id": "con_02_q03",
            "doc_id": "contract_02",
            "question": "What is the monthly payment amount?",
            "answer": "$12,000.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_02_q04",
            "doc_id": "contract_02",
            "question": "What is the total contract value?",
            "answer": "$72,000.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_02_q05",
            "doc_id": "contract_02",
            "question": "Who is the CEO of the consulting firm?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "con_02_q06",
            "doc_id": "contract_02",
            "question": "When does the agreement end?",
            "answer": "[DATE_3]",
            "answer_type": "pii_dependent",
            "notes": "Date is PII",
        },
        {
            "qa_id": "con_02_q07",
            "doc_id": "contract_02",
            "question": "What type of system is being migrated?",
            "answer": "Customer relationship management system.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_02_q08",
            "doc_id": "contract_02",
            "question": "What is the reference number for this agreement?",
            "answer": "[CASE_NUMBER_1]",
            "answer_type": "pii_dependent",
            "notes": "Case number is PII",
        },
        {
            "qa_id": "con_02_q09",
            "doc_id": "contract_02",
            "question": "Where are the Consultant's offices located?",
            "answer": "[ADDRESS_1]",
            "answer_type": "pii_dependent",
            "notes": "Address is PII",
        },
        {
            "qa_id": "con_02_q10",
            "doc_id": "contract_02",
            "question": "How is the total fee structured?",
            "answer": "In monthly installments of $12,000.",
            "answer_type": "non_pii",
            "notes": "",
        },
    ]
)

# --- contract_03 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "con_03_q01",
            "doc_id": "contract_03",
            "question": "What type of services does the Provider furnish?",
            "answer": "Regulatory compliance consulting services.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_03_q02",
            "doc_id": "contract_03",
            "question": "Who is the Provider firm?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
        {
            "qa_id": "con_03_q03",
            "doc_id": "contract_03",
            "question": "What is the monthly billing amount?",
            "answer": "$16,000.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_03_q04",
            "doc_id": "contract_03",
            "question": "Who is the Client's designated contact?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "con_03_q05",
            "doc_id": "contract_03",
            "question": "What governing law applies to this agreement?",
            "answer": "The laws of the District of Columbia.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_03_q06",
            "doc_id": "contract_03",
            "question": "What is the contract number?",
            "answer": "[CASE_NUMBER_1]",
            "answer_type": "pii_dependent",
            "notes": "Case number is PII",
        },
        {
            "qa_id": "con_03_q07",
            "doc_id": "contract_03",
            "question": "What is the total compensation?",
            "answer": "$96,000.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_03_q08",
            "doc_id": "contract_03",
            "question": "Who supervises the engagement for the Provider?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "con_03_q09",
            "doc_id": "contract_03",
            "question": "When does this MSA terminate?",
            "answer": "[DATE_3]",
            "answer_type": "pii_dependent",
            "notes": "Date is PII",
        },
        {
            "qa_id": "con_03_q10",
            "doc_id": "contract_03",
            "question": "What is the Client organization?",
            "answer": "[ORG_2]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
    ]
)

# --- contract_04 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "con_04_q01",
            "doc_id": "contract_04",
            "question": "What is the Contractor being engaged to develop?",
            "answer": "A machine learning inference engine for the Company's SaaS platform.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_04_q02",
            "doc_id": "contract_04",
            "question": "Who is the Contractor?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "con_04_q03",
            "doc_id": "contract_04",
            "question": "What is the hourly rate?",
            "answer": "$125 per hour.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_04_q04",
            "doc_id": "contract_04",
            "question": "What company is engaging the Contractor?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
        {
            "qa_id": "con_04_q05",
            "doc_id": "contract_04",
            "question": "What is the maximum total compensation?",
            "answer": "$60,000.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_04_q06",
            "doc_id": "contract_04",
            "question": "Who is the Company project lead?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "con_04_q07",
            "doc_id": "contract_04",
            "question": "Who owns the work product upon delivery?",
            "answer": "The Company.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_04_q08",
            "doc_id": "contract_04",
            "question": "What is the agreement ID?",
            "answer": "[CASE_NUMBER_1]",
            "answer_type": "pii_dependent",
            "notes": "Case number is PII",
        },
        {
            "qa_id": "con_04_q09",
            "doc_id": "contract_04",
            "question": "When does this agreement end?",
            "answer": "[DATE_3]",
            "answer_type": "pii_dependent",
            "notes": "Date is PII",
        },
        {
            "qa_id": "con_04_q10",
            "doc_id": "contract_04",
            "question": "What abbreviation is used for the Company?",
            "answer": "[ORG_3]",
            "answer_type": "pii_dependent",
            "notes": "Organization abbreviation is PII",
        },
    ]
)

# --- contract_05 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "con_05_q01",
            "doc_id": "contract_05",
            "question": "What is the purpose of the NDA?",
            "answer": "To share confidential clinical trial data for the purpose of statistical analysis consulting.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_05_q02",
            "doc_id": "contract_05",
            "question": "Who is the Receiving Party?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "con_05_q03",
            "doc_id": "contract_05",
            "question": "How long does this NDA remain in effect?",
            "answer": "Two years.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_05_q04",
            "doc_id": "contract_05",
            "question": "Who is the Disclosing Party organization?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
        {
            "qa_id": "con_05_q05",
            "doc_id": "contract_05",
            "question": "What remedies are available for breach?",
            "answer": "Injunctive relief in addition to monetary damages.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_05_q06",
            "doc_id": "contract_05",
            "question": "Who is the Chief Scientific Officer?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "con_05_q07",
            "doc_id": "contract_05",
            "question": "Can the Receiving Party share information with third parties?",
            "answer": "No, not without prior written consent of the Disclosing Party.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_05_q08",
            "doc_id": "contract_05",
            "question": "What is the NDA reference number?",
            "answer": "[CASE_NUMBER_1]",
            "answer_type": "pii_dependent",
            "notes": "Case number is PII",
        },
        {
            "qa_id": "con_05_q09",
            "doc_id": "contract_05",
            "question": "What type of data will be shared?",
            "answer": "Confidential clinical trial data.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_05_q10",
            "doc_id": "contract_05",
            "question": "What is the Receiving Party's email?",
            "answer": "[EMAIL_2]",
            "answer_type": "pii_dependent",
            "notes": "Email is PII",
        },
    ]
)

# --- contract_06 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "con_06_q01",
            "doc_id": "contract_06",
            "question": "What platform is being licensed?",
            "answer": "The HydroWatch monitoring platform.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_06_q02",
            "doc_id": "contract_06",
            "question": "Who is the Licensor?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
        {
            "qa_id": "con_06_q03",
            "doc_id": "contract_06",
            "question": "What is the annual license fee?",
            "answer": "$84,000, payable quarterly at $21,000.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_06_q04",
            "doc_id": "contract_06",
            "question": "Who negotiated the agreement for the Licensor?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "con_06_q05",
            "doc_id": "contract_06",
            "question": "What is the license type granted?",
            "answer": "Non-exclusive license.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_06_q06",
            "doc_id": "contract_06",
            "question": "Who is the Licensee?",
            "answer": "[ORG_2]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
        {
            "qa_id": "con_06_q07",
            "doc_id": "contract_06",
            "question": "What is the total liability cap?",
            "answer": "The annual license fee paid by Licensee.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_06_q08",
            "doc_id": "contract_06",
            "question": "Who negotiated for the Licensee?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "con_06_q09",
            "doc_id": "contract_06",
            "question": "How long is the license term?",
            "answer": "Three years.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "con_06_q10",
            "doc_id": "contract_06",
            "question": "What is the license number?",
            "answer": "[CASE_NUMBER_1]",
            "answer_type": "pii_dependent",
            "notes": "Case number is PII",
        },
    ]
)

# --- resume_01 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "res_01_q01",
            "doc_id": "resume_01",
            "question": "How many years of experience does the candidate have?",
            "answer": "8 years.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_01_q02",
            "doc_id": "resume_01",
            "question": "What is the candidate's name?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Candidate name is PII",
        },
        {
            "qa_id": "res_01_q03",
            "doc_id": "resume_01",
            "question": "What programming languages is the candidate proficient in?",
            "answer": "Python, SQL, Apache Spark, and AWS.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_01_q04",
            "doc_id": "resume_01",
            "question": "What is the candidate's email address?",
            "answer": "[EMAIL_1]",
            "answer_type": "pii_dependent",
            "notes": "Email is PII",
        },
        {
            "qa_id": "res_01_q05",
            "doc_id": "resume_01",
            "question": "By how much did the candidate reduce query latency?",
            "answer": "60% through partition optimization.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_01_q06",
            "doc_id": "resume_01",
            "question": "Where does the candidate currently work?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "res_01_q07",
            "doc_id": "resume_01",
            "question": "What degree did the candidate earn from UMBC?",
            "answer": "M.S. Computer Science.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_01_q08",
            "doc_id": "resume_01",
            "question": "What is the candidate's home address?",
            "answer": "[ADDRESS_1]",
            "answer_type": "pii_dependent",
            "notes": "Address is PII",
        },
        {
            "qa_id": "res_01_q09",
            "doc_id": "resume_01",
            "question": "How many events per day does the streaming pipeline process?",
            "answer": "2M events per day.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_01_q10",
            "doc_id": "resume_01",
            "question": "What is the candidate's LinkedIn URL?",
            "answer": "[URL_1]",
            "answer_type": "pii_dependent",
            "notes": "URL is PII",
        },
    ]
)

# --- resume_02 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "res_02_q01",
            "doc_id": "resume_02",
            "question": "How many years of experience does the candidate have?",
            "answer": "5 years.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_02_q02",
            "doc_id": "resume_02",
            "question": "What is the candidate's name?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Candidate name is PII",
        },
        {
            "qa_id": "res_02_q03",
            "doc_id": "resume_02",
            "question": "What technologies is the candidate skilled in?",
            "answer": "React, Node.js, TypeScript, and PostgreSQL.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_02_q04",
            "doc_id": "resume_02",
            "question": "What is the candidate's email address?",
            "answer": "[EMAIL_1]",
            "answer_type": "pii_dependent",
            "notes": "Email is PII",
        },
        {
            "qa_id": "res_02_q05",
            "doc_id": "resume_02",
            "question": "By how much did CI/CD pipelines reduce deployment time?",
            "answer": "75%.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_02_q06",
            "doc_id": "resume_02",
            "question": "Where is the candidate currently employed?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "res_02_q07",
            "doc_id": "resume_02",
            "question": "What was the code coverage of the automated testing suite?",
            "answer": "92%.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_02_q08",
            "doc_id": "resume_02",
            "question": "What is the candidate's phone number?",
            "answer": "[PHONE_1]",
            "answer_type": "pii_dependent",
            "notes": "Phone is PII",
        },
        {
            "qa_id": "res_02_q09",
            "doc_id": "resume_02",
            "question": "What certification does the candidate hold?",
            "answer": "AWS Certified Solutions Architect - Associate.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_02_q10",
            "doc_id": "resume_02",
            "question": "What is the candidate's portfolio URL?",
            "answer": "[URL_1]",
            "answer_type": "pii_dependent",
            "notes": "URL is PII",
        },
    ]
)

# --- resume_03 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "res_03_q01",
            "doc_id": "resume_03",
            "question": "How many years of experience does the candidate have?",
            "answer": "6 years.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_03_q02",
            "doc_id": "resume_03",
            "question": "What is the candidate's name?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Candidate name is PII",
        },
        {
            "qa_id": "res_03_q03",
            "doc_id": "resume_03",
            "question": "What technologies does the candidate specialize in?",
            "answer": "Kubernetes, Terraform, and AWS.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_03_q04",
            "doc_id": "resume_03",
            "question": "What is the candidate's email address?",
            "answer": "[EMAIL_1]",
            "answer_type": "pii_dependent",
            "notes": "Email is PII",
        },
        {
            "qa_id": "res_03_q05",
            "doc_id": "resume_03",
            "question": "By how much did the candidate reduce infrastructure costs?",
            "answer": "40% through container optimization.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_03_q06",
            "doc_id": "resume_03",
            "question": "Where does the candidate currently work?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "res_03_q07",
            "doc_id": "resume_03",
            "question": "What uptime SLA did the candidate achieve?",
            "answer": "99.99%.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_03_q08",
            "doc_id": "resume_03",
            "question": "What is the candidate's home address?",
            "answer": "[ADDRESS_1]",
            "answer_type": "pii_dependent",
            "notes": "Address is PII",
        },
        {
            "qa_id": "res_03_q09",
            "doc_id": "resume_03",
            "question": "How many microservices does the architecture serve?",
            "answer": "300+.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_03_q10",
            "doc_id": "resume_03",
            "question": "What is the candidate's GitHub URL?",
            "answer": "[URL_1]",
            "answer_type": "pii_dependent",
            "notes": "URL is PII",
        },
    ]
)

# --- resume_04 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "res_04_q01",
            "doc_id": "resume_04",
            "question": "How many years of experience does the candidate have?",
            "answer": "10 years.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_04_q02",
            "doc_id": "resume_04",
            "question": "What is the candidate's name?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Candidate name is PII",
        },
        {
            "qa_id": "res_04_q03",
            "doc_id": "resume_04",
            "question": "What is the candidate's area of expertise?",
            "answer": "Agile methodologies, roadmap planning, and stakeholder management.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_04_q04",
            "doc_id": "resume_04",
            "question": "What is the candidate's email address?",
            "answer": "[EMAIL_1]",
            "answer_type": "pii_dependent",
            "notes": "Email is PII",
        },
        {
            "qa_id": "res_04_q05",
            "doc_id": "resume_04",
            "question": "What ARR did the launched products generate?",
            "answer": "$4.2M ARR.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_04_q06",
            "doc_id": "resume_04",
            "question": "Where does the candidate currently work?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "res_04_q07",
            "doc_id": "resume_04",
            "question": "How many enterprise clients did the candidate serve at their second role?",
            "answer": "200+.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_04_q08",
            "doc_id": "resume_04",
            "question": "What is the candidate's phone number?",
            "answer": "[PHONE_1]",
            "answer_type": "pii_dependent",
            "notes": "Phone is PII",
        },
        {
            "qa_id": "res_04_q09",
            "doc_id": "resume_04",
            "question": "Where did the candidate earn their MBA?",
            "answer": "Georgetown University.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_04_q10",
            "doc_id": "resume_04",
            "question": "Who provides a professional reference?",
            "answer": "[PERSON_4]",
            "answer_type": "pii_dependent",
            "notes": "Reference name is PII",
        },
    ]
)

# --- resume_05 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "res_05_q01",
            "doc_id": "resume_05",
            "question": "How many years of experience does the candidate have?",
            "answer": "7 years.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_05_q02",
            "doc_id": "resume_05",
            "question": "What is the candidate's name?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Candidate name is PII",
        },
        {
            "qa_id": "res_05_q03",
            "doc_id": "resume_05",
            "question": "What design tools is the candidate proficient in?",
            "answer": "Figma, Sketch, and usability testing methodologies.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_05_q04",
            "doc_id": "resume_05",
            "question": "What is the candidate's email address?",
            "answer": "[EMAIL_1]",
            "answer_type": "pii_dependent",
            "notes": "Email is PII",
        },
        {
            "qa_id": "res_05_q05",
            "doc_id": "resume_05",
            "question": "By how much did the checkout redesign increase conversion?",
            "answer": "28%.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_05_q06",
            "doc_id": "resume_05",
            "question": "Where does the candidate currently work?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "res_05_q07",
            "doc_id": "resume_05",
            "question": "How many user interviews did the candidate conduct?",
            "answer": "150+.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_05_q08",
            "doc_id": "resume_05",
            "question": "What is the candidate's home address?",
            "answer": "[ADDRESS_1]",
            "answer_type": "pii_dependent",
            "notes": "Address is PII",
        },
        {
            "qa_id": "res_05_q09",
            "doc_id": "resume_05",
            "question": "Where did the candidate earn their MFA?",
            "answer": "Maryland Institute College of Art.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_05_q10",
            "doc_id": "resume_05",
            "question": "Who is the reference contact at the candidate's current employer?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Reference name is PII",
        },
    ]
)

# --- resume_06 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "res_06_q01",
            "doc_id": "resume_06",
            "question": "How many years of experience does the candidate have?",
            "answer": "4 years.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_06_q02",
            "doc_id": "resume_06",
            "question": "What is the candidate's name?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Candidate name is PII",
        },
        {
            "qa_id": "res_06_q03",
            "doc_id": "resume_06",
            "question": "What certifications does the candidate hold?",
            "answer": "CISSP and CEH.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_06_q04",
            "doc_id": "resume_06",
            "question": "What is the candidate's email address?",
            "answer": "[EMAIL_1]",
            "answer_type": "pii_dependent",
            "notes": "Email is PII",
        },
        {
            "qa_id": "res_06_q05",
            "doc_id": "resume_06",
            "question": "How many security incidents did the candidate investigate annually?",
            "answer": "400+.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_06_q06",
            "doc_id": "resume_06",
            "question": "Where does the candidate currently work?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "res_06_q07",
            "doc_id": "resume_06",
            "question": "What did the candidate author at their previous role?",
            "answer": "The incident response runbook adopted by the SOC team.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_06_q08",
            "doc_id": "resume_06",
            "question": "What is the candidate's phone number?",
            "answer": "[PHONE_1]",
            "answer_type": "pii_dependent",
            "notes": "Phone is PII",
        },
        {
            "qa_id": "res_06_q09",
            "doc_id": "resume_06",
            "question": "How many daily SIEM events did the candidate triage?",
            "answer": "50+.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "res_06_q10",
            "doc_id": "resume_06",
            "question": "Who is the reference from the candidate's current employer?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Reference name is PII",
        },
    ]
)

# --- email_01 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "eml_01_q01",
            "doc_id": "email_01",
            "question": "What was discussed at the meeting last Thursday?",
            "answer": "Blue Line Logistics' proposal for the mid-Atlantic distribution expansion.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_01_q02",
            "doc_id": "email_01",
            "question": "Who sent this email?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Sender name is PII",
        },
        {
            "qa_id": "eml_01_q03",
            "doc_id": "email_01",
            "question": "What attachments are included?",
            "answer": "Revised cost projections and the draft SLA.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_01_q04",
            "doc_id": "email_01",
            "question": "Who is the email addressed to?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Recipient name is PII",
        },
        {
            "qa_id": "eml_01_q05",
            "doc_id": "email_01",
            "question": "What is the sender's title?",
            "answer": "Director of Strategic Partnerships.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_01_q06",
            "doc_id": "email_01",
            "question": "Who should be contacted to schedule the follow-up call?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Assistant name is PII",
        },
        {
            "qa_id": "eml_01_q07",
            "doc_id": "email_01",
            "question": "What is the deadline for sending comments?",
            "answer": "[DATE_3]",
            "answer_type": "pii_dependent",
            "notes": "Date is PII",
        },
        {
            "qa_id": "eml_01_q08",
            "doc_id": "email_01",
            "question": "What company does the sender work for?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "eml_01_q09",
            "doc_id": "email_01",
            "question": "What is the subject of this email?",
            "answer": "Q3 Partnership Review.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_01_q10",
            "doc_id": "email_01",
            "question": "What type of expansion is being discussed?",
            "answer": "Mid-Atlantic distribution expansion.",
            "answer_type": "non_pii",
            "notes": "",
        },
    ]
)

# --- email_02 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "eml_02_q01",
            "doc_id": "email_02",
            "question": "What type of collaboration is being proposed?",
            "answer": "A 12-month joint research initiative on federated learning.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_02_q02",
            "doc_id": "email_02",
            "question": "Who sent this email?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Sender name is PII",
        },
        {
            "qa_id": "eml_02_q03",
            "doc_id": "email_02",
            "question": "What novel approach has the sender's team developed?",
            "answer": "A novel approach to federated learning.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_02_q04",
            "doc_id": "email_02",
            "question": "Who is the recipient of this email?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Recipient name is PII",
        },
        {
            "qa_id": "eml_02_q05",
            "doc_id": "email_02",
            "question": "What is the sender's title?",
            "answer": "VP of Research.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_02_q06",
            "doc_id": "email_02",
            "question": "Which university is involved in the proposed collaboration?",
            "answer": "[ORG_2]",
            "answer_type": "pii_dependent",
            "notes": "University name is PII",
        },
        {
            "qa_id": "eml_02_q07",
            "doc_id": "email_02",
            "question": "When would the research initiative begin?",
            "answer": "[DATE_2]",
            "answer_type": "pii_dependent",
            "notes": "Date is PII",
        },
        {
            "qa_id": "eml_02_q08",
            "doc_id": "email_02",
            "question": "What department at the university is mentioned?",
            "answer": "Artificial intelligence research lab.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_02_q09",
            "doc_id": "email_02",
            "question": "Who else will join the proposed call?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Colleague name is PII",
        },
        {
            "qa_id": "eml_02_q10",
            "doc_id": "email_02",
            "question": "What is the subject line of this email?",
            "answer": "Research Collaboration Proposal.",
            "answer_type": "non_pii",
            "notes": "",
        },
    ]
)

# --- email_03 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "eml_03_q01",
            "doc_id": "email_03",
            "question": "What is the email about?",
            "answer": "A due diligence update on the proposed acquisition of Trident Manufacturing Partners.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_03_q02",
            "doc_id": "email_03",
            "question": "Who sent this email?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Sender name is PII",
        },
        {
            "qa_id": "eml_03_q03",
            "doc_id": "email_03",
            "question": "What has the initial financial review identified?",
            "answer": "Several areas requiring further analysis.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_03_q04",
            "doc_id": "email_03",
            "question": "Who is compiling the revised projections?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Colleague name is PII",
        },
        {
            "qa_id": "eml_03_q05",
            "doc_id": "email_03",
            "question": "What is the subject of this email?",
            "answer": "Due Diligence Update - Trident Acquisition.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_03_q06",
            "doc_id": "email_03",
            "question": "Who is Trident's CFO?",
            "answer": "[PERSON_5]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "eml_03_q07",
            "doc_id": "email_03",
            "question": "By when will the financial statements be available?",
            "answer": "[DATE_2]",
            "answer_type": "pii_dependent",
            "notes": "Date is PII",
        },
        {
            "qa_id": "eml_03_q08",
            "doc_id": "email_03",
            "question": "What company does the sender work for?",
            "answer": "[ORG_2]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "eml_03_q09",
            "doc_id": "email_03",
            "question": "Where is Trident's headquarters located?",
            "answer": "[ADDRESS_1]",
            "answer_type": "pii_dependent",
            "notes": "Location is PII",
        },
        {
            "qa_id": "eml_03_q10",
            "doc_id": "email_03",
            "question": "Who is the email addressed to?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Recipient name is PII",
        },
    ]
)

# --- email_04 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "eml_04_q01",
            "doc_id": "email_04",
            "question": "What is the email about?",
            "answer": "The results of the Q3 security audit.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_04_q02",
            "doc_id": "email_04",
            "question": "Who sent this email?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Sender name is PII",
        },
        {
            "qa_id": "eml_04_q03",
            "doc_id": "email_04",
            "question": "Since when has the security monitoring engagement been active?",
            "answer": "Since March.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_04_q04",
            "doc_id": "email_04",
            "question": "Who is the recipient's CISO?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "eml_04_q05",
            "doc_id": "email_04",
            "question": "What type of assessment will be conducted next?",
            "answer": "Network penetration assessment.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_04_q06",
            "doc_id": "email_04",
            "question": "Who will lead the network penetration assessment?",
            "answer": "[PERSON_4]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "eml_04_q07",
            "doc_id": "email_04",
            "question": "What is the sender's title?",
            "answer": "Principal Security Consultant.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_04_q08",
            "doc_id": "email_04",
            "question": "What company does the sender work for?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "eml_04_q09",
            "doc_id": "email_04",
            "question": "What was the outcome of the preliminary findings presentation?",
            "answer": "The CISO approved the remediation timeline proposed.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_04_q10",
            "doc_id": "email_04",
            "question": "What is the sender's office address?",
            "answer": "[ADDRESS_2]",
            "answer_type": "pii_dependent",
            "notes": "Address is PII",
        },
    ]
)

# --- email_05 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "eml_05_q01",
            "doc_id": "email_05",
            "question": "What is the clinical trial drug being reviewed?",
            "answer": "CRX-4420.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_05_q02",
            "doc_id": "email_05",
            "question": "Who sent this email?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Sender name is PII",
        },
        {
            "qa_id": "eml_05_q03",
            "doc_id": "email_05",
            "question": "How many participants have been enrolled in the trial?",
            "answer": "240 participants.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_05_q04",
            "doc_id": "email_05",
            "question": "Who is the external reviewer?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "eml_05_q05",
            "doc_id": "email_05",
            "question": "How long is the review expected to take?",
            "answer": "Approximately three weeks.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_05_q06",
            "doc_id": "email_05",
            "question": "Who is the biostatistics contact?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "eml_05_q07",
            "doc_id": "email_05",
            "question": "What phase is the clinical trial in?",
            "answer": "Phase II.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_05_q08",
            "doc_id": "email_05",
            "question": "What company is running the trial?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "eml_05_q09",
            "doc_id": "email_05",
            "question": "How will the data be transmitted?",
            "answer": "Via a secure portal with encrypted files.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_05_q10",
            "doc_id": "email_05",
            "question": "What is the sender's office address?",
            "answer": "[ADDRESS_1]",
            "answer_type": "pii_dependent",
            "notes": "Address is PII",
        },
    ]
)

# --- email_06 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "eml_06_q01",
            "doc_id": "email_06",
            "question": "What type of project is being proposed?",
            "answer": "A mixed-use development project at Harbor Point.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_06_q02",
            "doc_id": "email_06",
            "question": "Who sent this email?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Sender name is PII",
        },
        {
            "qa_id": "eml_06_q03",
            "doc_id": "email_06",
            "question": "What design requirement must be met?",
            "answer": "The city's sustainability requirements.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_06_q04",
            "doc_id": "email_06",
            "question": "Who is the project architect?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Person name is PII",
        },
        {
            "qa_id": "eml_06_q05",
            "doc_id": "email_06",
            "question": "What is the sender's title?",
            "answer": "VP of Development.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "eml_06_q06",
            "doc_id": "email_06",
            "question": "Who is the email addressed to?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Recipient name is PII",
        },
        {
            "qa_id": "eml_06_q07",
            "doc_id": "email_06",
            "question": "By when will the final proposal be delivered?",
            "answer": "[DATE_2]",
            "answer_type": "pii_dependent",
            "notes": "Date is PII",
        },
        {
            "qa_id": "eml_06_q08",
            "doc_id": "email_06",
            "question": "What company does the sender work for?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "eml_06_q09",
            "doc_id": "email_06",
            "question": "Who completed the feasibility study?",
            "answer": "[ORG_4]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
        {
            "qa_id": "eml_06_q10",
            "doc_id": "email_06",
            "question": "Where were the preliminary designs presented?",
            "answer": "To the Baltimore Development Corporation.",
            "answer_type": "non_pii",
            "notes": "",
        },
    ]
)

# --- court_case_01 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "crt_01_q01",
            "doc_id": "court_case_01",
            "question": "What type of claim was wrongfully denied?",
            "answer": "Long-term disability claim.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_01_q02",
            "doc_id": "court_case_01",
            "question": "Who is the Plaintiff?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Plaintiff name is PII",
        },
        {
            "qa_id": "crt_01_q03",
            "doc_id": "court_case_01",
            "question": "What statute did the Defendant violate?",
            "answer": "29 U.S.C. 1133.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_01_q04",
            "doc_id": "court_case_01",
            "question": "Who is the presiding judge?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Judge name is PII",
        },
        {
            "qa_id": "crt_01_q05",
            "doc_id": "court_case_01",
            "question": "What was the ruling on the Defendant's motion for summary judgment?",
            "answer": "DENIED.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_01_q06",
            "doc_id": "court_case_01",
            "question": "What is the civil action number?",
            "answer": "[CASE_NUMBER_1]",
            "answer_type": "pii_dependent",
            "notes": "Case number is PII",
        },
        {
            "qa_id": "crt_01_q07",
            "doc_id": "court_case_01",
            "question": "What court is hearing this case?",
            "answer": "United States District Court, District of Maryland.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_01_q08",
            "doc_id": "court_case_01",
            "question": "Who is the Defendant?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "crt_01_q09",
            "doc_id": "court_case_01",
            "question": "What did the Defendant's denial letter fail to do?",
            "answer": "Failed to comply with the notice requirements of 29 U.S.C. 1133.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_01_q10",
            "doc_id": "court_case_01",
            "question": "In which exhibit was the Plaintiff's Social Security number referenced?",
            "answer": "Sealed Exhibit 3.",
            "answer_type": "non_pii",
            "notes": "Exhibit number is not PII",
        },
    ]
)

# --- court_case_02 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "crt_02_q01",
            "doc_id": "court_case_02",
            "question": "What type of legal action is this?",
            "answer": "Medical malpractice action.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_02_q02",
            "doc_id": "court_case_02",
            "question": "Who is the Plaintiff?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Plaintiff name is PII",
        },
        {
            "qa_id": "crt_02_q03",
            "doc_id": "court_case_02",
            "question": "What procedure is alleged to have been negligently performed?",
            "answer": "A spinal fusion procedure.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_02_q04",
            "doc_id": "court_case_02",
            "question": "Who is the presiding judge?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Judge name is PII",
        },
        {
            "qa_id": "crt_02_q05",
            "doc_id": "court_case_02",
            "question": "What ruling did the Court make on the motion to compel?",
            "answer": "Granted.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_02_q06",
            "doc_id": "court_case_02",
            "question": "What is the case number?",
            "answer": "[CASE_NUMBER_1]",
            "answer_type": "pii_dependent",
            "notes": "Case number is PII",
        },
        {
            "qa_id": "crt_02_q07",
            "doc_id": "court_case_02",
            "question": "What court is hearing this case?",
            "answer": "Circuit Court for Baltimore County, State of Maryland.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_02_q08",
            "doc_id": "court_case_02",
            "question": "Who is the Defendant?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "crt_02_q09",
            "doc_id": "court_case_02",
            "question": "What was the ruling on the motion to dismiss?",
            "answer": "Denied.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_02_q10",
            "doc_id": "court_case_02",
            "question": "What documents does the Plaintiff want produced?",
            "answer": "The operative notes.",
            "answer_type": "non_pii",
            "notes": "",
        },
    ]
)

# --- court_case_03 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "crt_03_q01",
            "doc_id": "court_case_03",
            "question": "What law did the Defendant allegedly violate?",
            "answer": "The Fair Debt Collection Practices Act.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_03_q02",
            "doc_id": "court_case_03",
            "question": "Who is the Plaintiff?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Plaintiff name is PII",
        },
        {
            "qa_id": "crt_03_q03",
            "doc_id": "court_case_03",
            "question": "What did the Plaintiff provide to the Defendant?",
            "answer": "Written notice to cease contacting her at her workplace.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_03_q04",
            "doc_id": "court_case_03",
            "question": "Who is the presiding judge?",
            "answer": "[PERSON_2]",
            "answer_type": "pii_dependent",
            "notes": "Judge name is PII",
        },
        {
            "qa_id": "crt_03_q05",
            "doc_id": "court_case_03",
            "question": "What was the ruling on the motion to dismiss?",
            "answer": "Denied; the Court found service was properly effectuated.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_03_q06",
            "doc_id": "court_case_03",
            "question": "What is the case number?",
            "answer": "[CASE_NUMBER_1]",
            "answer_type": "pii_dependent",
            "notes": "Case number is PII",
        },
        {
            "qa_id": "crt_03_q07",
            "doc_id": "court_case_03",
            "question": "What court is hearing this case?",
            "answer": "United States District Court, District of Maryland.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_03_q08",
            "doc_id": "court_case_03",
            "question": "Who is the Defendant?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "crt_03_q09",
            "doc_id": "court_case_03",
            "question": "What must the Defendant produce within thirty days?",
            "answer": "All call records.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_03_q10",
            "doc_id": "court_case_03",
            "question": "Where did the Plaintiff work?",
            "answer": "[ORG_3]",
            "answer_type": "pii_dependent",
            "notes": "Organization name is PII",
        },
    ]
)

# --- court_case_04 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "crt_04_q01",
            "doc_id": "court_case_04",
            "question": "What type of legal action is this?",
            "answer": "Housing discrimination action under the Fair Housing Act.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_04_q02",
            "doc_id": "court_case_04",
            "question": "Who is the Plaintiff?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Plaintiff name is PII",
        },
        {
            "qa_id": "crt_04_q03",
            "doc_id": "court_case_04",
            "question": "What is alleged as the basis for discrimination?",
            "answer": "Race.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_04_q04",
            "doc_id": "court_case_04",
            "question": "Who is the presiding judge?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Judge name is PII",
        },
        {
            "qa_id": "crt_04_q05",
            "doc_id": "court_case_04",
            "question": "What is the Court's ruling?",
            "answer": "Sufficient evidence to proceed to trial.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_04_q06",
            "doc_id": "court_case_04",
            "question": "What is the case number?",
            "answer": "[CASE_NUMBER_1]",
            "answer_type": "pii_dependent",
            "notes": "Case number is PII",
        },
        {
            "qa_id": "crt_04_q07",
            "doc_id": "court_case_04",
            "question": "What court is hearing this case?",
            "answer": "Circuit Court for Howard County, State of Maryland.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_04_q08",
            "doc_id": "court_case_04",
            "question": "Who is the Defendant?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "crt_04_q09",
            "doc_id": "court_case_04",
            "question": "What application was denied?",
            "answer": "A rental application.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_04_q10",
            "doc_id": "court_case_04",
            "question": "Who represents the Plaintiff?",
            "answer": "[PERSON_5]",
            "answer_type": "pii_dependent",
            "notes": "Attorney name is PII",
        },
    ]
)

# --- court_case_05 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "crt_05_q01",
            "doc_id": "court_case_05",
            "question": "What law was allegedly violated?",
            "answer": "The Family and Medical Leave Act.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_05_q02",
            "doc_id": "court_case_05",
            "question": "Who is the Plaintiff?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Plaintiff name is PII",
        },
        {
            "qa_id": "crt_05_q03",
            "doc_id": "court_case_05",
            "question": "What was the Plaintiff's job?",
            "answer": "Nurse practitioner.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_05_q04",
            "doc_id": "court_case_05",
            "question": "Who is the presiding judge?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Judge name is PII",
        },
        {
            "qa_id": "crt_05_q05",
            "doc_id": "court_case_05",
            "question": "What did the Court order?",
            "answer": "Reinstatement pending trial.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_05_q06",
            "doc_id": "court_case_05",
            "question": "What is the case number?",
            "answer": "[CASE_NUMBER_1]",
            "answer_type": "pii_dependent",
            "notes": "Case number is PII",
        },
        {
            "qa_id": "crt_05_q07",
            "doc_id": "court_case_05",
            "question": "What court is hearing this case?",
            "answer": "United States District Court, District of Maryland.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_05_q08",
            "doc_id": "court_case_05",
            "question": "Who is the Defendant?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "crt_05_q09",
            "doc_id": "court_case_05",
            "question": "What is the basis for the wrongful termination claim?",
            "answer": "Retaliation for taking approved medical leave.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_05_q10",
            "doc_id": "court_case_05",
            "question": "Who represents the Plaintiff?",
            "answer": "[PERSON_5]",
            "answer_type": "pii_dependent",
            "notes": "Attorney name is PII",
        },
    ]
)

# --- court_case_06 QA ---
QA_PAIRS.extend(
    [
        {
            "qa_id": "crt_06_q01",
            "doc_id": "court_case_06",
            "question": "What type of legal action is this?",
            "answer": "Product liability action.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_06_q02",
            "doc_id": "court_case_06",
            "question": "Who is the Plaintiff?",
            "answer": "[PERSON_1]",
            "answer_type": "pii_dependent",
            "notes": "Plaintiff name is PII",
        },
        {
            "qa_id": "crt_06_q03",
            "doc_id": "court_case_06",
            "question": "What type of equipment was defective?",
            "answer": "Hydraulic equipment.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_06_q04",
            "doc_id": "court_case_06",
            "question": "Who is the presiding judge?",
            "answer": "[PERSON_3]",
            "answer_type": "pii_dependent",
            "notes": "Judge name is PII",
        },
        {
            "qa_id": "crt_06_q05",
            "doc_id": "court_case_06",
            "question": "What was the ruling on the motion for summary judgment?",
            "answer": "Denied.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_06_q06",
            "doc_id": "court_case_06",
            "question": "What is the case number?",
            "answer": "[CASE_NUMBER_1]",
            "answer_type": "pii_dependent",
            "notes": "Case number is PII",
        },
        {
            "qa_id": "crt_06_q07",
            "doc_id": "court_case_06",
            "question": "What court is hearing this case?",
            "answer": "Circuit Court for Anne Arundel County, State of Maryland.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_06_q08",
            "doc_id": "court_case_06",
            "question": "Who is the Defendant?",
            "answer": "[ORG_1]",
            "answer_type": "pii_dependent",
            "notes": "Company name is PII",
        },
        {
            "qa_id": "crt_06_q09",
            "doc_id": "court_case_06",
            "question": "What must the Defendant produce?",
            "answer": "Internal safety audit reports.",
            "answer_type": "non_pii",
            "notes": "",
        },
        {
            "qa_id": "crt_06_q10",
            "doc_id": "court_case_06",
            "question": "Who represents the Plaintiff?",
            "answer": "[PERSON_5]",
            "answer_type": "pii_dependent",
            "notes": "Attorney name is PII",
        },
    ]
)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_all() -> bool:
    """Verify every span offset matches the document text. Return True if OK."""
    ok = True
    for doc_id, doc in DOCUMENTS.items():
        text = doc["text"]
        for i, s in enumerate(doc["spans"]):
            actual = text[s["start"] : s["end"]]
            if actual != s["text"]:
                print(
                    f"MISMATCH {doc_id} span[{i}]: "
                    f"expected {s['text']!r}, got {actual!r} "
                    f"at [{s['start']}:{s['end']}]",
                    file=sys.stderr,
                )
                ok = False
    return ok


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def write_samples() -> None:
    """Write .txt files to data/samples/."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for doc_id, doc in DOCUMENTS.items():
        path = SAMPLES_DIR / f"{doc_id}.txt"
        path.write_text(doc["text"], encoding="utf-8")
        print(f"  wrote {path} ({len(doc['text'])} chars)")


def write_gold_jsonl() -> None:
    """Write data/gold/handlabel.jsonl."""
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    path = GOLD_DIR / "handlabel.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for doc_id, doc in DOCUMENTS.items():
            record = {
                "doc_id": doc_id,
                "text": doc["text"],
                "spans": doc["spans"],
                "doc_type": doc["doc_type"],
                "language": "en",
                "source": "handlabel",
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  wrote {path} ({len(DOCUMENTS)} docs)")


def write_qa_jsonl() -> None:
    """Write data/gold/qa_template.jsonl."""
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    path = GOLD_DIR / "qa_template.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for qa in QA_PAIRS:
            fh.write(json.dumps(qa, ensure_ascii=False) + "\n")
    print(f"  wrote {path} ({len(QA_PAIRS)} QA pairs)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    print("Verifying span offsets...")
    if not verify_all():
        print("FAILED: span offset mismatches detected.", file=sys.stderr)
        return 1
    print("All spans verified OK.\n")

    # Statistics
    total_spans = sum(len(d["spans"]) for d in DOCUMENTS.values())
    pii_dep = sum(1 for qa in QA_PAIRS if qa["answer_type"] == "pii_dependent")
    non_pii = sum(1 for qa in QA_PAIRS if qa["answer_type"] == "non_pii")
    print(f"Documents: {len(DOCUMENTS)}")
    print(f"Total PII spans: {total_spans}")
    print(f"QA pairs: {len(QA_PAIRS)} ({pii_dep} pii_dependent, {non_pii} non_pii)\n")

    print("Writing sample documents...")
    write_samples()
    print()

    print("Writing gold annotations...")
    write_gold_jsonl()
    print()

    print("Writing QA template...")
    write_qa_jsonl()
    print()

    # Final verification: re-read and check
    print("Re-reading and verifying handlabel.jsonl...")
    handlabel_path = GOLD_DIR / "handlabel.jsonl"
    errors = 0
    with handlabel_path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            record = json.loads(line)
            text = record["text"]
            for i, s in enumerate(record["spans"]):
                actual = text[s["start"] : s["end"]]
                if actual != s["text"]:
                    print(
                        f"  MISMATCH line {line_no} span[{i}]: {s['text']!r} != {actual!r}",
                        file=sys.stderr,
                    )
                    errors += 1
    if errors:
        print(f"FAILED: {errors} mismatches in written file.", file=sys.stderr)
        return 1

    print("All written data verified. Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

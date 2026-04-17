"""
Dental AI Diagnostic System - ENHANCED VERSION (FIXED)
"""

# ============================================
# FIX FOR PYTORCH 2.6+
# ============================================
import torch
import ultralytics.nn.tasks
torch.serialization.add_safe_globals([ultralytics.nn.tasks.DetectionModel])

# ============================================
# IMPORTS
# ============================================
import gradio as gr
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
from openai import OpenAI
import json
import os
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
import matplotlib.pyplot as plt
from io import BytesIO
import base64

# ============================================
# CONFIGURATION
# ============================================

YOUR_MODEL_PATH = "dental.pt"
YOUR_OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")  # Use environment variable!
CONFIDENCE_THRESHOLD = 0.5
ENABLE_OPENAI = False  # Set to True if you have API key

# ============================================
# LOAD MODEL
# ============================================

print("📂 Loading your YOLOv8 model...")
try:
    model = YOLO(YOUR_MODEL_PATH)
    print(f"✅ Model loaded successfully!")
    print(f"📋 Can detect: {model.names}")
except Exception as e:
    print(f"❌ Error: {e}")
    exit(1)

# ============================================
# SETUP OPENAI
# ============================================

client = None
if ENABLE_OPENAI and YOUR_OPENAI_KEY:
    try:
        client = OpenAI(api_key=YOUR_OPENAI_KEY)
        print("✅ OpenAI client initialized")
    except Exception as e:
        print(f"⚠️ OpenAI setup failed: {e}")
        client = None
else:
    print("⚠️ OpenAI not configured. Using template responses.")

# ============================================
# TOOTH NUMBERING FUNCTION
# ============================================

def get_tooth_number(x_position, y_position, image_width, image_height):
    """Estimate tooth number based on position in X-ray"""
    norm_x = x_position / image_width
    norm_y = y_position / image_height
    
    # Determine arch
    if norm_y < 0.4:
        arch = "Upper"
        if norm_x < 0.5:
            prefix = 1  # Right side
            side = "Right"
        else:
            prefix = 2  # Left side
            side = "Left"
    else:
        arch = "Lower"
        if norm_x < 0.5:
            prefix = 4  # Right side
            side = "Right"
        else:
            prefix = 3  # Left side
            side = "Left"
    
    # Determine tooth position
    if norm_x < 0.2 or norm_x > 0.8:
        position = 8
        position_name = "Third Molar"
    elif norm_x < 0.3 or norm_x > 0.7:
        position = 7
        position_name = "Second Molar"
    elif norm_x < 0.4 or norm_x > 0.6:
        position = 6
        position_name = "First Molar"
    elif norm_x < 0.5:
        position = 5
        position_name = "Second Premolar"
    else:
        position = 4
        position_name = "First Premolar"
    
    tooth_num = f"{prefix}{position}"
    
    return {
        "number": tooth_num,
        "name": position_name,
        "arch": arch,
        "side": side
    }

# ============================================
# SEVERITY ASSESSMENT
# ============================================

def assess_severity(class_name, confidence, box_size, image_size):
    """Assess severity based on confidence and box size"""
    if class_name.lower() not in ['caries', 'cavity']:
        return "Normal", "green", "No treatment needed"
    
    # Calculate relative size
    box_area = box_size[0] * box_size[1]
    image_area = image_size[0] * image_size[1]
    relative_size = box_area / image_area
    
    # Severity scoring
    severity_score = 0
    
    if confidence > 0.7:
        severity_score += 3
    elif confidence > 0.5:
        severity_score += 2
    else:
        severity_score += 1
    
    if relative_size > 0.05:
        severity_score += 3
    elif relative_size > 0.02:
        severity_score += 2
    else:
        severity_score += 1
    
    if severity_score >= 5:
        severity = "Severe"
        color = "darkred"
        recommendation = "Immediate treatment recommended"
    elif severity_score >= 3:
        severity = "Moderate"
        color = "red"
        recommendation = "Schedule treatment soon"
    else:
        severity = "Early Stage"
        color = "orange"
        recommendation = "Monitor and consider preventive care"
    
    return severity, color, recommendation

# ============================================
# DRAW BOXES WITH SEVERITY
# ============================================

def draw_boxes_with_severity(image_array, detection_results):
    """Draws colored boxes with severity indicators"""
    image = Image.fromarray(image_array.astype('uint8'))
    draw = ImageDraw.Draw(image)
    
    try:
        font = ImageFont.truetype("arial.ttf", 20)
        small_font = ImageFont.truetype("arial.ttf", 14)
    except:
        font = ImageFont.load_default()
        small_font = font
    
    for result in detection_results:
        boxes = result.boxes
        if boxes is None:
            continue
            
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            
            if confidence < CONFIDENCE_THRESHOLD:
                continue
            
            box_width = x2 - x1
            box_height = y2 - y1
            image_size = image_array.shape[:2]
            
            if class_name.lower() in ['caries', 'cavity']:
                severity, color, recommendation = assess_severity(
                    class_name, confidence, (box_width, box_height), image_size
                )
                label = f"{class_name} - {severity} ({confidence:.0%})"
            else:
                color = "green"
                label = f"{class_name} ({confidence:.0%})"
            
            # Draw box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
            
            # Draw label background
            bbox = draw.textbbox((x1, y1-30), label, font=font)
            draw.rectangle(bbox, fill=color)
            draw.text((x1, y1-30), label, fill="white", font=font)
            
            # Add urgent indicator for severe
            if class_name.lower() in ['caries', 'cavity'] and severity == "Severe":
                draw.text((x1, y2+5), "⚠️ URGENT", fill="darkred", font=small_font)
    
    return np.array(image)

# ============================================
# EXTRACT ENHANCED FINDINGS
# ============================================

def extract_enhanced_findings(detection_results, image_shape):
    """Extracts detailed findings with positions and severity"""
    findings = []
    height, width = image_shape[:2]
    
    for result in detection_results:
        boxes = result.boxes
        if boxes is None:
            continue
            
        for box in boxes:
            confidence = float(box.conf[0])
            if confidence < CONFIDENCE_THRESHOLD:
                continue
            
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            
            # Get tooth information
            tooth_info = get_tooth_number(center_x, center_y, width, height)
            
            # Assess severity
            if class_name.lower() in ['caries', 'cavity']:
                box_size = (x2-x1, y2-y1)
                severity, color, recommendation = assess_severity(
                    class_name, confidence, box_size, (width, height)
                )
            else:
                severity = "Healthy"
                recommendation = "No treatment needed"
            
            findings.append({
                "what": class_name,
                "confidence": f"{confidence:.0%}",
                "confidence_value": confidence,
                "location": f"Tooth #{tooth_info['number']} ({tooth_info['arch']} {tooth_info['side']} {tooth_info['name']})",
                "tooth_number": tooth_info['number'],
                "severity": severity,
                "recommendation": recommendation,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
    
    # Sort by confidence
    findings.sort(key=lambda x: x['confidence_value'], reverse=True)
    return findings

# ============================================
# GENERATE ENHANCED REPORT
# ============================================

def generate_enhanced_report(findings_list, patient_info=None):
    """Generates detailed report with statistics"""
    
    if not findings_list:
        return {
            "description": "No dental issues detected in this X-ray. All teeth appear healthy.",
            "treatment": "Continue regular dental check-ups every 6 months. Maintain good oral hygiene.",
            "summary": "✅ Healthy dentition",
            "statistics": {"total_findings": 0, "severity_breakdown": {}}
        }
    
    # Calculate statistics
    total_findings = len(findings_list)
    severity_counts = {}
    type_counts = {}
    
    for f in findings_list:
        severity = f['severity']
        severity_counts[severity] = severity_counts.get(severity, 0) + 1
        
        finding_type = f['what']
        type_counts[finding_type] = type_counts.get(finding_type, 0) + 1
    
    # Generate summary
    if 'Severe' in severity_counts:
        summary = f"⚠️ URGENT: {severity_counts['Severe']} severe issue(s) detected requiring immediate attention"
    elif 'Moderate' in severity_counts:
        summary = f"⚠️ {severity_counts['Moderate']} moderate issue(s) detected - treatment recommended"
    else:
        summary = f"✓ {total_findings} finding(s) detected - monitor and follow up"
    
    description = generate_template_description(findings_list, severity_counts, type_counts)
    treatment = generate_template_treatment(findings_list)
    priority = generate_template_priority(findings_list)
    
    return {
        "description": description,
        "treatment": treatment,
        "priority": priority,
        "summary": summary,
        "statistics": {
            "total_findings": total_findings,
            "severity_breakdown": severity_counts,
            "type_breakdown": type_counts
        }
    }

def generate_template_description(findings, severity_counts, type_counts):
    """Template-based description"""
    desc_parts = []
    
    if 'Severe' in severity_counts:
        desc_parts.append(f"⚠️ {severity_counts['Severe']} severe caries/cavities detected")
    if 'Moderate' in severity_counts:
        desc_parts.append(f"{severity_counts['Moderate']} moderate cavities found")
    if 'Early Stage' in severity_counts:
        desc_parts.append(f"{severity_counts['Early Stage']} early stage caries identified")
    
    for finding in findings[:3]:
        desc_parts.append(f"Tooth #{finding['tooth_number']}: {finding['what']} ({finding['severity']})")
    
    return " ".join(desc_parts)

def generate_template_treatment(findings):
    """Generate treatment recommendations"""
    treatments = []
    for finding in findings:
        if finding['severity'] == "Severe":
            treatments.append(f"Tooth #{finding['tooth_number']}: Immediate restoration needed")
        elif finding['severity'] == "Moderate":
            treatments.append(f"Tooth #{finding['tooth_number']}: Schedule filling")
        elif finding['severity'] == "Early Stage":
            treatments.append(f"Tooth #{finding['tooth_number']}: Monitor and fluoride treatment")
    
    if not treatments:
        return "No immediate treatment required. Continue regular dental hygiene."
    
    return " • " + "\n • ".join(treatments[:5])

def generate_template_priority(findings):
    """Generate priority list - FIXED VERSION"""
    severe = [f for f in findings if f['severity'] == "Severe"]
    moderate = [f for f in findings if f['severity'] == "Moderate"]
    
    if severe:
        # Fixed: Avoid nested quotes by using variable
        if len(severe) > 1:
            severe_numbers = ', '.join([f'#{f["tooth_number"]}' for f in severe[1:]])
            return f"Priority 1: Address tooth #{severe[0]['tooth_number']} immediately. Other severe issues: {severe_numbers}"
        else:
            return f"Priority 1: Address tooth #{severe[0]['tooth_number']} immediately"
    elif moderate:
        return f"Priority: Schedule treatment for {len(moderate)} moderate finding(s) within 2-4 weeks"
    else:
        return "Low priority - monitor at next regular checkup"

# ============================================
# VISUALIZATION DASHBOARD
# ============================================

def create_visualization_dashboard(findings):
    """Create statistical charts"""
    if not findings:
        return None
    
    # Severity distribution
    severity_counts = {}
    for f in findings:
        severity = f['severity']
        severity_counts[severity] = severity_counts.get(severity, 0) + 1
    
    # Create chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # Severity pie chart
    if severity_counts:
        labels = list(severity_counts.keys())
        sizes = list(severity_counts.values())
        colors_pie = ['darkred' if x=='Severe' else 'orange' if x=='Moderate' else 'gold' if x=='Early Stage' else 'green' for x in labels]
        ax1.pie(sizes, labels=labels, colors=colors_pie, autopct='%1.1f%%', startangle=90)
        ax1.set_title('Severity Distribution')
    
    # Finding types
    type_counts = {}
    for f in findings:
        ftype = f['what']
        type_counts[ftype] = type_counts.get(ftype, 0) + 1
    
    if type_counts:
        types = list(type_counts.keys())
        counts = list(type_counts.values())
        colors_bar = ['red' if 'caries' in t.lower() or 'cavity' in t.lower() else 'green' for t in types]
        ax2.bar(types, counts, color=colors_bar)
        ax2.set_title('Findings by Type')
        ax2.set_ylabel('Count')
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    
    # Convert to base64
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode()
    plt.close()
    
    return f'<img src="data:image/png;base64,{img_base64}" style="width:100%">'

# ============================================
# MAIN ANALYSIS FUNCTION
# ============================================

def analyze_xray(image, confidence_threshold, patient_name="", patient_age=""):
    """Enhanced main analysis function"""
    if image is None:
        return None, "Please upload an X-ray image first.", None
    
    global CONFIDENCE_THRESHOLD
    CONFIDENCE_THRESHOLD = confidence_threshold
    
    print("🔍 Running enhanced detection...")
    
    # Run detection
    results = model(image, conf=CONFIDENCE_THRESHOLD)
    
    # Draw enhanced boxes
    annotated_image = draw_boxes_with_severity(image, results)
    
    # Extract enhanced findings
    findings = extract_enhanced_findings(results, image.shape)
    
    # Generate enhanced report
    patient_info = {"name": patient_name, "age": patient_age} if patient_name else None
    report = generate_enhanced_report(findings, patient_info)
    
    # Create visualization
    viz_html = create_visualization_dashboard(findings)
    
    # Format findings for display
    if findings:
        findings_table = "| # | Finding | Location | Severity | Confidence |\n|---|---|---|---|---|\n"
        for i, f in enumerate(findings[:10], 1):
            findings_table += f"| {i} | {f['what']} | {f['location']} | {f['severity']} | {f['confidence']} |\n"
    else:
        findings_table = "No significant findings detected."
    
    # Generate final report
    final_report = f"""
## 🦷 ENHANCED DENTAL ANALYSIS REPORT

### 📊 Summary
{report['summary']}

### 📈 Statistics
- **Total Findings:** {report['statistics']['total_findings']}
- **Severity:** {json.dumps(report['statistics']['severity_breakdown'], indent=2)}
- **Types:** {json.dumps(report['statistics']['type_breakdown'], indent=2)}

### 📋 Detailed Findings
{findings_table}

### 📝 Clinical Description
{report['description']}

### 💊 Treatment Plan
{report['treatment']}

### ⚡ Priority
{report['priority']}

### 📅 Generated
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---
⚠️ **Important**: This is an AI-assisted analysis. Always consult with a licensed dentist.
"""
    
    return annotated_image, final_report, viz_html

# ============================================
# CREATE WEB INTERFACE
# ============================================

def create_enhanced_web_app():
    with gr.Blocks(title="Enhanced Dental AI System", theme=gr.themes.Soft()) as app:
        
        gr.Markdown("""
        # 🦷 Enhanced AI Dental Diagnostic System
        
        **Professional-grade dental X-ray analysis with severity assessment and tooth numbering**
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(label="Upload Dental X-ray", type="numpy", height=400)
                
                with gr.Group():
                    gr.Markdown("### Patient Information (Optional)")
                    patient_name = gr.Textbox(label="Patient Name", placeholder="Enter patient name")
                    patient_age = gr.Number(label="Age", minimum=0, maximum=120, step=1)
                
                confidence_slider = gr.Slider(
                    minimum=0.1, maximum=0.9, value=0.5, step=0.05,
                    label="Detection Confidence Threshold"
                )
                
                analyze_btn = gr.Button("🔍 Analyze X-ray", variant="primary", size="lg")
                clear_btn = gr.Button("🗑️ Clear", size="sm")
            
            with gr.Column(scale=1):
                output_image = gr.Image(label="Detection Results", type="numpy", height=400)
                output_text = gr.Markdown(label="Clinical Report", value="### Ready\n\nUpload an X-ray and click 'Analyze' to begin.")
        
        with gr.Row():
            visualization = gr.HTML(label="📊 Analytics Dashboard")
        
        # Connect functions
        analyze_btn.click(
            fn=analyze_xray,
            inputs=[input_image, confidence_slider, patient_name, patient_age],
            outputs=[output_image, output_text, visualization]
        )
        
        clear_btn.click(
            fn=lambda: [None, "### Ready\n\nUpload an X-ray and click 'Analyze' to begin.", None],
            outputs=[output_image, output_text, visualization]
        )
        
        gr.Markdown("""
        ---
        **⚠️ Disclaimer**: For research/education only. Not for clinical diagnosis.
        """)
    
    return app

# ============================================
# RUN THE APPLICATION
# ============================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting ENHANCED Dental AI System")
    print("="*60)
    print(f"📁 Model: {YOUR_MODEL_PATH}")
    print(f"🎯 Default confidence: {CONFIDENCE_THRESHOLD}")
    print(f"🤖 OpenAI: {'Enabled' if client else 'Disabled'}")
    print("\n🌐 Web interface starting...")
    print("💡 Open http://localhost:7860 in your browser")
    print("="*60 + "\n")
    
    app = create_enhanced_web_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
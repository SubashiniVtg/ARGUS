# # src/fake_document_detection.py
# # Fake Document Detection system
# import cv2
# import numpy as np
# import pytesseract
# from PIL import Image, ImageEnhance
# import re
# import json
# from pathlib import Path
# import hashlib
# import requests
# from datetime import datetime

# class FakeDocumentDetector:
#     def __init__(self):
#         self.font_patterns = {
#             'arial': r'[A-Za-z0-9\s]+',
#             'times': r'[A-Za-z0-9\s]+',
#             'helvetica': r'[A-Za-z0-9\s]+'
#         }
        
#         # Common document templates and patterns
#         self.document_templates = {
#             'passport': {
#                 'keywords': ['passport', 'republic', 'issued', 'expires', 'date of birth'],
#                 'patterns': [r'[A-Z]{2}\d{7}', r'\d{2}/\d{2}/\d{4}']
#             },
#             'driver_license': {
#                 'keywords': ['driver', 'license', 'class', 'endorsements', 'restrictions'],
#                 'patterns': [r'[A-Z]\d{8}', r'\d{2}/\d{2}/\d{4}']
#             },
#             'id_card': {
#                 'keywords': ['identification', 'card', 'issued', 'expires'],
#                 'patterns': [r'\d{3}-\d{2}-\d{4}', r'\d{9}']
#             }
#         }
    
#     def detect_document_type(self, image_path):
#         """Detect the type of document in the image"""
#         try:
#             # Extract text from image
#             text = self._extract_text_from_image(image_path)
#             if not text:
#                 return None
            
#             text_lower = text.lower()
#             scores = {}
            
#             for doc_type, template in self.document_templates.items():
#                 score = 0
                
#                 # Check for keywords
#                 for keyword in template['keywords']:
#                     if keyword in text_lower:
#                         score += 1
                
#                 # Check for patterns
#                 for pattern in template['patterns']:
#                     if re.search(pattern, text, re.IGNORECASE):
#                         score += 2
                
#                 scores[doc_type] = score
            
#             # Return document type with highest score
#             if scores:
#                 return max(scores, key=scores.get)
#             return None
            
#         except Exception as e:
#             print(f"Error detecting document type: {e}")
#             return None
    
#     def analyze_document_authenticity(self, image_path):
#         """Comprehensive document authenticity analysis"""
#         results = {
#             'authentic': True,
#             'confidence': 1.0,
#             'issues': [],
#             'details': {}
#         }
        
#         try:
#             # Load image
#             image = cv2.imread(image_path)
#             if image is None:
#                 return {'authentic': False, 'confidence': 0.0, 'issues': ['invalid_image']}
            
#             # Extract text
#             text = self._extract_text_from_image(image_path)
#             results['details']['extracted_text'] = text
            
#             # Check for common fake document indicators
#             issues = []
#             confidence = 1.0
            
#             # 1. Check for inconsistent fonts
#             font_issues = self._check_font_consistency(image)
#             if font_issues:
#                 issues.extend(font_issues)
#                 confidence *= 0.7
            
#             # 2. Check for text alignment issues
#             alignment_issues = self._check_text_alignment(image)
#             if alignment_issues:
#                 issues.extend(alignment_issues)
#                 confidence *= 0.8
            
#             # 3. Check for image quality inconsistencies
#             quality_issues = self._check_image_quality(image)
#             if quality_issues:
#                 issues.extend(quality_issues)
#                 confidence *= 0.6
            
#             # 4. Check for metadata inconsistencies
#             metadata_issues = self._check_metadata_consistency(image_path)
#             if metadata_issues:
#                 issues.extend(metadata_issues)
#                 confidence *= 0.5
            
#             # 5. Check for common fake document patterns
#             pattern_issues = self._check_fake_patterns(text, image)
#             if pattern_issues:
#                 issues.extend(pattern_issues)
#                 confidence *= 0.4
            
#             # 6. Check for digital manipulation signs
#             manipulation_issues = self._check_digital_manipulation(image)
#             if manipulation_issues:
#                 issues.extend(manipulation_issues)
#                 confidence *= 0.3
            
#             results['issues'] = issues
#             results['confidence'] = max(0.0, confidence)
#             results['authentic'] = len(issues) == 0
            
#             return results
            
#         except Exception as e:
#             print(f"Error analyzing document authenticity: {e}")
#             return {'authentic': False, 'confidence': 0.0, 'issues': ['analysis_error']}
    
#     def _extract_text_from_image(self, image_path):
#         """Extract text from image using OCR"""
#         try:
#             # Load image
#             image = Image.open(image_path)
            
#             # Enhance image for better OCR
#             enhancer = ImageEnhance.Contrast(image)
#             enhanced = enhancer.enhance(2.0)
            
#             # Extract text
#             text = pytesseract.image_to_string(enhanced)
#             return text.strip()
            
#         except Exception as e:
#             print(f"Error extracting text: {e}")
#             return ""
    
#     def _check_font_consistency(self, image):
#         """Check for font consistency issues"""
#         issues = []
        
#         try:
#             # Convert to grayscale
#             gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
#             # Detect text regions
#             # This is a simplified approach - in practice, you'd use more sophisticated text detection
#             edges = cv2.Canny(gray, 50, 150)
#             contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
#             # Analyze text regions for consistency
#             text_regions = []
#             for contour in contours:
#                 if cv2.contourArea(contour) > 100:
#                     x, y, w, h = cv2.boundingRect(contour)
#                     if 0.1 < w/h < 10:  # Reasonable aspect ratio for text
#                         text_regions.append((x, y, w, h))
            
#             # Check for inconsistent text sizes
#             if len(text_regions) > 1:
#                 heights = [region[3] for region in text_regions]
#                 height_std = np.std(heights)
#                 height_mean = np.mean(heights)
                
#                 if height_std > height_mean * 0.5:  # High variation in text size
#                     issues.append('inconsistent_text_sizes')
            
#             return issues
            
#         except Exception as e:
#             print(f"Error checking font consistency: {e}")
#             return []
    
#     def _check_text_alignment(self, image):
#         """Check for text alignment issues"""
#         issues = []
        
#         try:
#             # Convert to grayscale
#             gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
#             # Detect horizontal lines (common in documents)
#             horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
#             horizontal_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, horizontal_kernel)
            
#             # Check if text aligns with detected lines
#             # This is a simplified check
#             line_contours, _ = cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
#             if len(line_contours) > 0:
#                 # Check for misaligned text
#                 # In practice, you'd compare text baselines with detected lines
#                 issues.append('potential_alignment_issues')
            
#             return issues
            
#         except Exception as e:
#             print(f"Error checking text alignment: {e}")
#             return []
    
#     def _check_image_quality(self, image):
#         """Check for image quality inconsistencies"""
#         issues = []
        
#         try:
#             # Convert to grayscale
#             gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
#             # Check for blur
#             blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
#             if blur_score < 100:  # Low blur score indicates blurry image
#                 issues.append('blurry_image')
            
#             # Check for noise
#             noise_score = np.std(gray)
#             if noise_score > 50:  # High noise
#                 issues.append('noisy_image')
            
#             # Check for compression artifacts
#             # This is a simplified check
#             edges = cv2.Canny(gray, 50, 150)
#             edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
#             if edge_density > 0.3:  # High edge density might indicate compression artifacts
#                 issues.append('compression_artifacts')
            
#             return issues
            
#         except Exception as e:
#             print(f"Error checking image quality: {e}")
#             return []
    
#     def _check_metadata_consistency(self, image_path):
#         """Check for metadata inconsistencies"""
#         issues = []
        
#         try:
#             from PIL.ExifTags import TAGS
            
#             image = Image.open(image_path)
#             exifdata = image.getexif()
            
#             if exifdata:
#                 # Check for suspicious metadata
#                 for tag_id in exifdata:
#                     tag = TAGS.get(tag_id, tag_id)
#                     data = exifdata.get(tag_id)
                    
#                     # Check for software that might indicate editing
#                     if tag == 'Software' and data:
#                         if any(editor in str(data).lower() for editor in ['photoshop', 'gimp', 'paint']):
#                             issues.append('editing_software_detected')
                    
#                     # Check for creation date inconsistencies
#                     if tag == 'DateTime' and data:
#                         try:
#                             creation_date = datetime.strptime(str(data), '%Y:%m:%d %H:%M:%S')
#                             # Check if date is reasonable (not too far in future/past)
#                             current_date = datetime.now()
#                             if abs((creation_date - current_date).days) > 3650:  # 10 years
#                                 issues.append('suspicious_creation_date')
#                         except:
#                             pass
            
#             return issues
            
#         except Exception as e:
#             print(f"Error checking metadata: {e}")
#             return []
    
#     def _check_fake_patterns(self, text, image):
#         """Check for common fake document patterns"""
#         issues = []
        
#         if not text:
#             return issues
        
#         # Check for common fake document indicators
#         fake_indicators = [
#             'sample', 'demo', 'test', 'fake', 'example',
#             'not valid', 'for demonstration', 'void'
#         ]
        
#         text_lower = text.lower()
#         for indicator in fake_indicators:
#             if indicator in text_lower:
#                 issues.append(f'fake_indicator_found: {indicator}')
        
#         # Check for suspicious number patterns
#         # Look for repeated or sequential numbers
#         numbers = re.findall(r'\d+', text)
#         if len(numbers) > 5:
#             # Check for sequential patterns
#             numeric_values = [int(num) for num in numbers if len(num) > 2]
#             if len(numeric_values) > 1:
#                 differences = [numeric_values[i+1] - numeric_values[i] for i in range(len(numeric_values)-1)]
#                 if len(set(differences)) == 1:  # All differences are the same
#                     issues.append('sequential_number_pattern')
        
#         return issues
    
#     def _check_digital_manipulation(self, image):
#         """Check for signs of digital manipulation"""
#         issues = []
        
#         try:
#             # Convert to grayscale
#             gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
#             # Check for copy-paste artifacts
#             # Look for repeated patterns
#             h, w = gray.shape
#             if h > 100 and w > 100:
#                 # Divide image into blocks and compare
#                 block_size = 50
#                 blocks = []
#                 for i in range(0, h-block_size, block_size):
#                     for j in range(0, w-block_size, block_size):
#                         block = gray[i:i+block_size, j:j+block_size]
#                         blocks.append(block)
                
#                 # Check for identical blocks
#                 identical_blocks = 0
#                 for i in range(len(blocks)):
#                     for j in range(i+1, len(blocks)):
#                         if np.array_equal(blocks[i], blocks[j]):
#                             identical_blocks += 1
                
#                 if identical_blocks > 2:
#                     issues.append('copy_paste_artifacts')
            
#             # Check for cloning artifacts using simple correlation
#             # This is a simplified approach
#             correlation_threshold = 0.95
#             for i in range(0, h-50, 25):
#                 for j in range(0, w-50, 25):
#                     region1 = gray[i:i+50, j:j+50]
#                     for k in range(i+50, h-50, 25):
#                         for l in range(j+50, w-50, 25):
#                             region2 = gray[k:k+50, l:l+50]
#                             if region1.shape == region2.shape:
#                                 correlation = cv2.matchTemplate(region1, region2, cv2.TM_CCOEFF_NORMED)[0][0]
#                                 if correlation > correlation_threshold:
#                                     issues.append('potential_cloning')
#                                     break
#                         if issues:
#                             break
#                     if issues:
#                         break
#                 if issues:
#                     break
            
#             return issues
            
#         except Exception as e:
#             print(f"Error checking digital manipulation: {e}")
#             return []

# def detect_fake_document(image_path):
#     """Main function to detect fake documents"""
#     detector = FakeDocumentDetector()
    
#     # Detect document type
#     document_type = detector.detect_document_type(image_path)
    
#     # Analyze authenticity
#     authenticity_result = detector.analyze_document_authenticity(image_path)
    
#     return {
#         'document_type': document_type,
#         'authenticity_analysis': authenticity_result,
#         'is_fake': not authenticity_result.get('authentic', True),
#         'confidence': authenticity_result.get('confidence', 0.0),
#         'issues': authenticity_result.get('issues', [])
#     }

import torch, cv2, pytesseract, os, json
import numpy as np
from PIL import Image, ExifTags
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from src.fake_document_detection.model_loader import load_docauth_model

MODEL_PATH = "models/docauth_cnn.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 1️⃣ Load the CNN model
model = load_docauth_model(MODEL_PATH)
model.to(DEVICE).eval()

# 2️⃣ Preprocess for CNN input
def preprocess_image(img_path):
    img = Image.open(img_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])
    return transform(img).unsqueeze(0).to(DEVICE), np.array(img)

# 3️⃣ OCR Consistency Check
def check_text_consistency(img_path):
    try:
        text = pytesseract.image_to_string(Image.open(img_path))
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        repeated = len(lines) - len(set(lines))
        suspicious = repeated > len(lines)*0.3
        return {"ocr_text": text, "text_tamper": suspicious}
    except Exception as e:
        return {"ocr_error": str(e)}

# 4️⃣ Metadata Check
def check_metadata(img_path):
    try:
        img = Image.open(img_path)
        exif = {ExifTags.TAGS.get(k): v for k, v in img._getexif().items()} if img._getexif() else {}
        suspicious = any("Adobe" in str(v) for v in exif.values())
        return {"metadata": exif, "metadata_tamper": suspicious}
    except Exception as e:
        return {"metadata_error": str(e)}

# 5️⃣ GradCAM Visualization
def generate_heatmap(img_path):
    try:
        input_tensor, img_np = preprocess_image(img_path)
        target_layer = model.layer4[-1] if hasattr(model, "layer4") else list(model.children())[-1]
        cam = GradCAM(model=model, target_layers=[target_layer])
        grayscale_cam = cam(input_tensor=input_tensor)[0, :]
        visualization = show_cam_on_image(img_np.astype(np.float32)/255.0, grayscale_cam, use_rgb=True)
        out_path = os.path.join("outputs", os.path.basename(img_path).split('.')[0] + "_doc_heatmap.jpg")
        Image.fromarray(visualization).save(out_path)
        return out_path
    except Exception as e:
        return str(e)

# 6️⃣ Main Detection Function
def detect_fake_document(file_path):
    try:
        # Model Prediction
        tensor, _ = preprocess_image(file_path)
        with torch.no_grad():
            pred = torch.sigmoid(model(tensor)).item()
        score = round(float(pred), 3)

        # Heatmap
        heatmap_path = generate_heatmap(file_path)

        # Additional Checks
        ocr_check = check_text_consistency(file_path)
        meta_check = check_metadata(file_path)

        explanation = (
            f"AI model score: {score:.2f}. "
            f"Text tampering: {'Yes' if ocr_check.get('text_tamper') else 'No'}. "
            f"Metadata tampering: {'Yes' if meta_check.get('metadata_tamper') else 'No'}."
        )

        return {
            "type": "document",
            "ai_prob": score,
            "score": score,
            "heatmap": heatmap_path,
            "ocr_text": ocr_check.get("ocr_text", ""),
            "text_tamper": ocr_check.get("text_tamper", False),
            "metadata": meta_check.get("metadata", {}),
            "metadata_tamper": meta_check.get("metadata_tamper", False),
            "explanation": explanation
        }
    except Exception as e:
        return {"error": str(e)}

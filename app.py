import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import urllib.request
import ssl
import plotly.express as px
import pandas as pd

# SSL bypass (strictly for local development on macOS certificate blocks)
ssl._create_default_https_context = ssl._create_unverified_context

# ====================== PAGE CONFIG ======================
st.set_page_config(
    page_title="FairVision | Age Analytics",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ====================== CUSTOM CSS ======================
st.markdown("""
<style>
    .main-title {
        font-size: 42px;
        font-weight: 700;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 8px;
    }
    .subtitle {
        font-size: 20px;
        text-align: center;
        color: #475569;
        margin-bottom: 30px;
    }
    .stButton>button {
        width: 100%;
    }
    .result-card {
        background-color: #F8FAFC;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #1E40AF;
    }
    .warning-box {
        background-color: #FEF3C7;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #D97706;
    }
</style>
""", unsafe_allow_html=True)

# ====================== MODEL DEFINITION ======================
class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=True),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = torch.relu(out)
        return out

class ResNetAgeClassifier(nn.Module):
    def __init__(self, block, num_blocks, num_classes=9):
        super().__init__()
        self.in_planes = 32
        self.conv1 = nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=True)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.layer1 = self._make_layer(block, 32, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 64, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 128, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 256, num_blocks[3], stride=2)
        
        self.fc = nn.Linear(256, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = nn.functional.adaptive_avg_pool2d(out, (1, 1))
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out

def ResNet18_Custom(num_classes=9):
    return ResNetAgeClassifier(BasicBlock, [2, 2, 2, 2], num_classes)

# ====================== CONSTANTS ======================
AGE_NAMES = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
MODEL_PATH = "best_fairface_model.pth"

# ====================== DOWNLOAD MODEL ======================
def download_model():
    if not os.path.exists(MODEL_PATH):
        # Direct URL via urllib instead of gdown package dependency
        gdrive_url = "https://docs.google.com/uc?export=download&id=1qDmCBYhxkKPP-hKGMoqBbdB-IJGZd65Q"
        with st.spinner("Downloading model weights from Google Drive (one-time)..."):
            try:
                urllib.request.urlretrieve(gdrive_url, MODEL_PATH)
                st.success("✅ Model downloaded successfully")
            except Exception as e:
                st.error(f"Download failed: {e}")
                return False
    return True

download_model()

# ====================== LOAD MODEL ======================
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet18_Custom(num_classes=9)
    
    if os.path.exists(MODEL_PATH):
        try:
            checkpoint = torch.load(MODEL_PATH, map_location=device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint)
            model.to(device)
            model.eval()
            return model, device
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None, device
    return None, device

model, device = load_model()

# ====================== TRANSFORMS ======================
inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ====================== SIDEBAR ======================
with st.sidebar:
    st.header("⚙️ Settings")
    st.info("**FairVision** - Bias-Aware Age Classification")
    
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.3)
    
    st.markdown("---")
    st.markdown("**Model Info**")
    st.caption("ResNet-18 • FairFace Dataset • 9 Age Groups")

# ====================== MAIN UI ======================
st.markdown('<div class="main-title">👁️ FairVision Audit Portal</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Detecting & Mitigating Bias in CNN Age Group Classification</div>', unsafe_allow_html=True)

tab1, tab2 = st.tabs(["📊 Live Evaluation", "📜 Responsible AI & Documentation"])

with tab1:
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.subheader("Upload Face Image")
        uploaded_file = st.file_uploader(
            "Supported formats: JPG, JPEG, PNG",
            type=["jpg", "jpeg", "png"],
            help="For best results, use clear, well-lit frontal face images."
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)

    with col_right:
        if uploaded_file and model is not None:
            if st.button("🔍 Run Analysis", type="primary", use_container_width=True):
                with st.spinner("Analyzing image with FairVision model..."):
                    try:
                        img_tensor = inference_transform(image).unsqueeze(0).to(device)
                        
                        with torch.no_grad():
                            outputs = model(img_tensor)
                            probabilities = torch.softmax(outputs[0], dim=0)
                        
                        # Top predictions
                        top3_probs, top3_idx = torch.topk(probabilities, 3)
                        
                        st.success("✅ Analysis Complete")
                        
                        # Results Card
                        st.markdown("### **Prediction Results**")
                        
                        data = []
                        for i in range(3):
                            prob = float(top3_probs[i])
                            label = AGE_NAMES[int(top3_idx[i])]
                            data.append({"Age Group": label, "Confidence": prob})
                        
                        df = pd.DataFrame(data)
                        
                        # Bar Chart
                        fig = px.bar(
                            df, 
                            x="Confidence", 
                            y="Age Group", 
                            orientation='h',
                            text_auto='.1%',
                            color="Confidence",
                            color_continuous_scale='Blues'
                        )
                        fig.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20))
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Detailed probabilities
                        st.markdown("**All Age Groups**")
                        for i, (prob, idx) in enumerate(zip(probabilities, range(9))):
                            label = AGE_NAMES[idx]
                            st.progress(float(prob), text=f"{label} — {prob:.1%}")
                            
                    except Exception as e:
                        st.error(f"Prediction error: {e}")
        elif uploaded_file:
            st.warning("Model is not loaded. Please check model file.")

with tab2:
    st.subheader("Responsible AI Blueprint")
    
    st.markdown("""
    <div class="warning-box">
        <h4>⚠️ Important Disclaimer</h4>
        <p>This prototype is designed for <b>research and educational purposes only</b>. 
        It should not be used in high-stakes decisions, law enforcement, or production biometric systems.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**System Limitations**")
        st.write("""
        - Performance varies across demographic groups (known bias in baseline models)
        - Higher error rates observed in certain ethnic groups due to dataset distribution
        - Not intended for real-world deployment without further fairness mitigation
        """)
    
    with col_b:
        st.markdown("**Fairness Interventions Applied**")
        st.write("""
        - Class-weighted loss
        - Targeted oversampling
        - Ongoing bias auditing on FairFace dataset
        """)

    st.markdown("---")
    st.markdown("""
    **Institute of Software Engineering (IJSE)** Certified AI & ML Engineer Diploma Project  
    Lecturer: Dasun Athukorala | Academic Year: 2025/2026
    """)

st.caption("FairVision • Prototype for Bias Detection & Mitigation Research")
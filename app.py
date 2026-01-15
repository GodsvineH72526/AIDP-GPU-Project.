import streamlit as st
from diffusers import StableDiffusionPipeline
import torch

# 1. App Layout and Title
st.set_page_config(page_title="AIDP GPU Generator", page_icon="⚡")
st.title("⚡ AIDP Image Generator")
st.caption("Powered by Decentralized Compute on AIDP Network")

# 2. Load Model (Cached so it doesn't reload on every click)
@st.cache_resource
def load_pipeline():
    # Using a reliable, lightweight model for demonstration
    model_id = "runwayml/stable-diffusion-v1-5"
    
    # Check if CUDA is available, otherwise warn user
    if not torch.cuda.is_available():
        st.error("❌ No GPU found! This app requires the AIDP GPU to function.")
        return None

    # Load pipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, 
        torch_dtype=torch.float16
    )
    pipe = pipe.to("cuda") # Offload to AIDP GPU
    return pipe

# Initialize
with st.spinner("Connecting to AIDP GPU and loading models..."):
    pipe = load_pipeline()

# 3. Sidebar Stats (Proof of Compute)
with st.sidebar:
    st.header("Compute Stats")
    st.info("System Status: Online")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1)
        st.success(f"**GPU:** {gpu_name}")
        st.write(f"**VRAM:** {vram_gb} GB")
        st.write("**Provider:** AIDP Network")
    else:
        st.error("Using CPU (Slow)")

# 4. Main Interface
prompt = st.text_area("Enter your prompt:", "A futuristic city on Mars, cinematic lighting, highly detailed, 8k")

if st.button("Generate Image", type="primary"):
    if pipe:
        with st.spinner("⚡ Rendering on AIDP GPU..."):
            try:
                # Run generation
                image = pipe(prompt).images[0]
                st.image(image, caption="Generated via AIDP Compute", use_column_width=True)
                st.success("Compute task completed successfully.")
            except Exception as e:
                st.error(f"Error during generation: {e}")

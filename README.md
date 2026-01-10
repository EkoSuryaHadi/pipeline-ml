# 🛢️ Pipeline Integrity Management System

AI-Powered Predictive Maintenance System for Pipeline Integrity Management

## 🚀 Quick Deploy to Streamlit Cloud

### Step 1: Prepare Your Repository

1. **Create a new GitHub repository:**
   - Go to https://github.com/new
   - Name: `pipeline-integrity-system`
   - Set to Public
   - Click "Create repository"

2. **Upload files to GitHub:**
   ```
   pipeline-integrity-system/
   ├── app.py                          # Main application file
   ├── requirements.txt                # Python dependencies
   ├── .streamlit/
   │   └── config.toml                # Streamlit configuration
   ├── README.md                       # This file
   └── pipeline_integrity_dataset.csv  # (Optional) Your data file
   ```

### Step 2: Deploy to Streamlit Cloud

1. **Go to Streamlit Cloud:**
   - Visit: https://share.streamlit.io/
   - Click "Sign in with GitHub"
   - Authorize Streamlit

2. **Create New App:**
   - Click "New app"
   - Select your repository: `your-username/pipeline-integrity-system`
   - Branch: `main` or `master`
   - Main file path: `app.py`
   - Click "Deploy!"

3. **Wait for deployment:**
   - First deployment takes 2-5 minutes
   - Streamlit will install dependencies
   - App will auto-restart on code changes

### Step 3: Access Your App

Your app will be available at:
```
https://[your-app-name].streamlit.app
```

## 📋 Requirements

- Python 3.8+
- Internet connection for deployment
- GitHub account
- Streamlit Cloud account (free)

## 🔧 Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run locally
streamlit run app.py
```

## 📊 Features

- ✅ Real-time Risk Assessment
- ✅ Historical Trend Analysis
- ✅ Cost Optimization
- ✅ Interactive Pipeline Map
- ✅ AI-Powered RUL Prediction
- ✅ Anomaly Detection
- ✅ Comprehensive Reports

## 🗺️ Data Format

If you have your own data, upload CSV with these columns:

| Column Name | Type | Required | Description |
|------------|------|----------|-------------|
| Segment_ID | int/string | Yes | Unique segment identifier |
| Inspection_Date | date | Yes | Date of inspection |
| Target_RUL_Years | float | Yes | Remaining Useful Life |
| Avg_Pressure_psi | float | Yes | Operating pressure |
| ILI_Defect_Depth_Percent | float | Yes | Defect depth percentage |
| ILI_Defect_Length_in | float | No | Defect length in inches |
| Corrosion_Rate_in_yr | float | No | Corrosion rate |
| Soil_Type | string | No | Soil classification |
| Latitude | float | No | GPS latitude |
| Longitude | float | No | GPS longitude |

## 🔐 Security Notes

- No sensitive data is stored
- All processing happens in-memory
- Data is not shared with third parties
- Compliant with API 1160 & ASME B31.8S

## 📞 Support

For issues or questions:
- Create an issue on GitHub
- Email: your-email@example.com

## 📄 License

MIT License - Free to use for commercial and personal projects

---

**Built with ❤️ using Streamlit**
from fastapi import FastAPI, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
import os

# ----------------------------
# Original Class
# ----------------------------
class LifestyleDietOptimizer:
    def __init__(self, api_key):
        os.environ["GROQ_API_KEY"] = api_key
        self.llm = ChatGroq(
            model="llama3-70b-8192",
            temperature=0.7
        )

    def create_diet_chart_prompt(self):
        return PromptTemplate(
            input_variables=[
                "age", "gender", "activity_level", "health_goals", "dietary_restrictions"
            ],
            template="""You are a certified nutritionist and lifestyle coach. 
            Based on:
            - Age: {age}
            - Gender: {gender}
            - Activity level: {activity_level}
            - Health goals: {health_goals}
            - Dietary restrictions: {dietary_restrictions}

            Create a detailed 7-day diet plan with:
            - Breakfast, lunch, dinner, and 2 snacks per day
            - Calorie estimates
            - Nutritional balance explanation
            """
        )

    def create_lifestyle_prompt(self):
        return PromptTemplate(
            input_variables=[
                "age", "activity_level", "health_goals", "stress_level", "sleep_hours"
            ],
            template="""You are a certified lifestyle and wellness coach. 
            Based on:
            - Age: {age}
            - Activity level: {activity_level}
            - Health goals: {health_goals}
            - Stress level: {stress_level}/10
            - Average sleep: {sleep_hours} hours

            Give a weekly lifestyle improvement plan including:
            - Exercise schedule
            - Sleep improvement tips
            - Stress management activities
            - Habit building recommendations
            """
        )

    def generate_diet_plan(self, user_data):
        chain = self.create_diet_chart_prompt() | self.llm
        return chain.invoke(user_data).content

    def generate_lifestyle_plan(self, user_data):
        chain = self.create_lifestyle_prompt() | self.llm
        return chain.invoke(user_data).content

    def generate_comprehensive_plan(self, user_data):
        diet_plan = self.generate_diet_plan(user_data)
        lifestyle_plan = self.generate_lifestyle_plan(user_data)
        return {
            "diet_plan": diet_plan,
            "lifestyle_plan": lifestyle_plan,
            "generated_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

# ----------------------------
# FastAPI App
# ----------------------------
app = FastAPI()

# Allow CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace "*" with your React app's URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request model
class UserData(BaseModel):
    age: str
    gender: str
    activity_level: str
    health_goals: str
    dietary_restrictions: str
    stress_level: str
    sleep_hours: str
    api_key: str

# ----------------------------
# Endpoints
# ----------------------------

@app.post("/generate_diet_plan")
async def generate_diet(user_data: UserData):
    try:
        optimizer = LifestyleDietOptimizer(user_data.api_key)
        diet_plan = optimizer.generate_diet_plan(user_data.dict())
        return {"diet_plan": diet_plan}
    except Exception as e:
        return {"error": str(e)}

@app.post("/generate_lifestyle_plan")
async def generate_lifestyle(user_data: UserData):
    try:
        optimizer = LifestyleDietOptimizer(user_data.api_key)
        lifestyle_plan = optimizer.generate_lifestyle_plan(user_data.dict())
        return {"lifestyle_plan": lifestyle_plan}
    except Exception as e:
        return {"error": str(e)}

@app.post("/generate_comprehensive_plan")
async def generate_full_plan(user_data: UserData):
    try:
        optimizer = LifestyleDietOptimizer(user_data.api_key)
        plan_data = optimizer.generate_comprehensive_plan(user_data.dict())
        return plan_data
    except Exception as e:
        return {"error": str(e)}

# ----------------------------
# Run the app
# ----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("test:app", host="0.0.0.0", port=8000, reload=True)

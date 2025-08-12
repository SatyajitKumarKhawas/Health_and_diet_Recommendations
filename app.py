import os
from datetime import datetime
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate

class LifestyleDietOptimizer:
    def __init__(self, api_key):
        """Initialize the optimizer with Groq API key"""
        os.environ["GROQ_API_KEY"] = api_key
        self.llm = ChatGroq(
            model="llama3-70b-8192",  # Groq's best reasoning model
            temperature=0.7
        )

    def create_diet_chart_prompt(self):
        return PromptTemplate(
            input_variables=[
                "age", "gender", "activity_level", "health_goals", "dietary_restrictions"
            ],
            template="""You are a certified nutritionist and lifestyle coach. 
            Based on the following user details:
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
        print("🔄 Generating your diet plan...")
        diet_plan = self.generate_diet_plan(user_data)

        print("🔄 Generating your lifestyle plan...")
        lifestyle_plan = self.generate_lifestyle_plan(user_data)

        return {
            "diet_plan": diet_plan,
            "lifestyle_plan": lifestyle_plan,
            "generated_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

    def save_plan_to_file(self, plan_data, filename="health_plan.txt"):
        with open(filename, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("PERSONALIZED HEALTH & LIFESTYLE OPTIMIZATION PLAN\n")
            f.write("=" * 80 + "\n")
            f.write(f"Generated on: {plan_data['generated_date']}\n\n")

            f.write("🥗 DIET PLAN\n")
            f.write("=" * 50 + "\n")
            f.write(plan_data["diet_plan"] + "\n\n")

            f.write("🏃 LIFESTYLE PLAN\n")
            f.write("=" * 50 + "\n")
            f.write(plan_data["lifestyle_plan"])

        print(f"✅ Plan saved to {filename}")

def collect_user_data():
    """Ask only the most essential inputs"""
    print("📋 Quick questions for your personalized plan:\n")
    return {
        "age": input("Age: ").strip() or "30",
        "gender": input("Gender (M/F/Other): ").strip() or "Not specified",
        "activity_level": input("Activity Level (Low/Moderate/High): ").strip() or "Moderate",
        "health_goals": input("Main Health Goal: ").strip() or "General health",
        "dietary_restrictions": input("Any Dietary Restrictions: ").strip() or "None",
        "stress_level": input("Stress Level (1-10): ").strip() or "5",
        "sleep_hours": input("Average Sleep Hours: ").strip() or "7"
    }

def main():
    print("🌟 Welcome to the AI-Powered Lifestyle & Diet Optimizer (Groq) 🌟\n")
    api_key = input("Enter your Groq API key: ").strip()
    if not api_key:
        print("❌ API key is required.")
        return

    try:
        optimizer = LifestyleDietOptimizer(api_key)
        user_data = collect_user_data()

        print("\n🚀 Generating your plan...\n")
        plan_data = optimizer.generate_comprehensive_plan(user_data)

        optimizer.save_plan_to_file(plan_data)

        if input("\nDisplay plan now? (y/n): ").strip().lower() in ["y", "yes"]:
            print("\n🥗 DIET PLAN:\n", plan_data["diet_plan"])
            print("\n🏃 LIFESTYLE PLAN:\n", plan_data["lifestyle_plan"])

    except Exception as e:
        print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main()

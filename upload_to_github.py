#!/usr/bin/env python3
"""
GitHub Upload Helper Script
This script helps you upload your diabetes prediction project to GitHub.
"""

import os
import subprocess
import sys

def run_command(command, description):
    """Run a git command and handle errors"""
    print(f"\n🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error during {description}:")
        print(f"Command: {command}")
        print(f"Error: {e.stderr}")
        return False

def main():
    print("🚀 GitHub Upload Helper for Diabetes Prediction Project")
    print("=" * 60)
    
    # Check if git is installed
    if not run_command("git --version", "Checking Git installation"):
        print("❌ Git is not installed. Please install Git first.")
        return
    
    # Check if we're in a git repository
    if not os.path.exists(".git"):
        print("📁 Initializing Git repository...")
        if not run_command("git init", "Initializing Git repository"):
            return
    
    # Add all files
    if not run_command("git add .", "Adding files to Git"):
        return
    
    # Check status
    print("\n📋 Current Git status:")
    subprocess.run("git status", shell=True)
    
    # Initial commit
    if not run_command('git commit -m "Initial commit: Enhanced diabetes prediction project with comprehensive visualizations"', "Creating initial commit"):
        return
    
    # Add remote repository
    remote_url = "https://github.com/Moustafawzy/diabetes-prediction-project-for-detecting-pregnancy.git"
    print(f"\n🔗 Adding remote repository: {remote_url}")
    
    # Check if remote already exists
    result = subprocess.run("git remote -v", shell=True, capture_output=True, text=True)
    if "origin" not in result.stdout:
        if not run_command(f'git remote add origin {remote_url}', "Adding remote repository"):
            return
    else:
        print("✅ Remote repository already exists.")
    
    # Push to GitHub
    print("\n📤 Pushing to GitHub...")
    print("Note: You may be prompted for your GitHub credentials.")
    
    if not run_command("git branch -M main", "Setting main branch"):
        return
    
    if not run_command("git push -u origin main", "Pushing to GitHub"):
        print("\n💡 If you encounter authentication issues:")
        print("1. Use GitHub CLI: gh auth login")
        print("2. Or use Personal Access Token")
        print("3. Or configure SSH keys")
        return
    
    print("\n🎉 Success! Your project has been uploaded to GitHub!")
    print(f"📱 View your repository at: {remote_url}")
    print("\n📊 Next steps:")
    print("1. Add a description to your repository")
    print("2. Add topics/tags to make it discoverable")
    print("3. Consider adding a .gitignore file if not present")
    print("4. Update the dataset path in the code for public use")

if __name__ == "__main__":
    main() 
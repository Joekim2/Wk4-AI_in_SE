import unittest
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import WebDriverException

class LoginTestSuite(unittest.TestCase):
    def setUp(self):
        self.driver = webdriver.Chrome()
        self.driver.maximize_window()
    
    def tearDown(self):
        if hasattr(self, 'driver'):
            self.driver.quit()

    def test_valid_login(self):
        """Test with valid credentials"""
        try:
            self.driver.get("https://example.com/login")
            
            username = WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located((By.ID, "username"))
            )
            password = self.driver.find_element(By.ID, "password")
            submit = self.driver.find_element(By.ID, "login-button")
            
            username.send_keys("testuser@example.com")
            password.send_keys("SecurePass123!")
            submit.click()
            
            self.assertIn("dashboard", self.driver.current_url)
        except WebDriverException as e:
            self.fail(f"Test failed: {str(e)}")
    
    def test_invalid_credentials(self):
        """Test with invalid credentials"""
        try:
            self.driver.get("https://example.com/login")
            
            username = self.driver.find_element(By.ID, "username")
            password = self.driver.find_element(By.ID, "password")
            submit = self.driver.find_element(By.ID, "login-button")
            
            username.send_keys("testuser@example.com")
            password.send_keys("wrongpassword")
            submit.click()
            
            error = WebDriverWait(self.driver, 5).until(
                EC.presence_of_element_located((By.CLASS_NAME, "error-message"))
            )
            self.assertIn("Invalid credentials", error.text)
        except WebDriverException as e:
            self.fail(f"Test failed: {str(e)}")

if __name__ == '__main__':
    unittest.main()
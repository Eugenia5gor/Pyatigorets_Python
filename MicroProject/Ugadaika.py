# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 13:26:22 2026

@author: zheny
"""

#import random #модуль для создания рандомных чисел
from random import randint
rand = randint(1,9)#загадываем число
#print(rand)
guess = input("Введите число (от 1 до 9): ")

while guess != rand:
    print("Не угадал")
    break
else: 
        print("Угадал")
        

list1 = ['a', 'b', 'c']
list2 = ['a', 'b', 'c', 'd']

print(list1 in list2)
print(all(element in list2 for element in list1))
print(set(list1).issubset(set(list2)))
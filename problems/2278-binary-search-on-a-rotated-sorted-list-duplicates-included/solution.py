def rotated_search(nums, target):
    """Return (min_value, rotation_index, target_index)."""
    min_value = nums[0]
    rotation_index = 0
    target_index = -1

    for i in range(1, len(nums)):
        if nums[i] < nums[i - 1]:
            rotation_index = i
            min_value = nums[i]
            break

    for i in range(len(nums)):
        if nums[i] == target:
            target_index = i
            break

    return (min_value, rotation_index, target_index)
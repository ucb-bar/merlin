int *__errno(void) {
    static int value;
    return &value;
}

export class ApiError extends Error {
  /**
   * @param {string} code machine-readable code, e.g. SESSION_NOT_FOUND
   * @param {string} message user-safe message
   * @param {number} status HTTP status (0 for network errors)
   */
  constructor(code, message, status) {
    super(message);
    this.name = 'ApiError';
    this.code = code;
    this.status = status;
  }
}
